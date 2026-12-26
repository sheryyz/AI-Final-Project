"""Per-track constant-velocity Kalman prediction in pixels and frames."""
from math import sqrt

import numpy as np


def _measurement(box):
    xyxy = np.asarray(box, dtype=np.float64)
    if xyxy.shape != (4,) or not np.isfinite(xyxy).all():
        raise ValueError("Expected four finite xyxy coordinates")
    x1, y1, x2, y2 = xyxy
    if x2 < x1 or y2 < y1:
        raise ValueError("Reversed xyxy coordinates")
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, max(1., x2 - x1), max(1., y2 - y1)])


class Motion:
    """Four independent position/velocity pairs for cx, cy, width and height.

    Construct from a track's first observation. Predict once per subsequent
    frame, then update only when a measurement is assigned to this track.
    """

    def __init__(self, box):
        self._pos = _measurement(box)
        self._vel = np.zeros(4)
        self._set_noise()
        # Each 2x2 covariance has three independent entries. The first
        # measurement establishes position but gives little velocity detail.
        self._pp = self._measurement_var.copy()
        self._pv = np.zeros(4)
        self._vv = (self._scale * (0.10, 0.10, 0.04, 0.04)) ** 2

    def _set_noise(self):
        # Hold this scale fixed across misses so extrapolated width/height
        # cannot amplify process noise. Floors protect very small detections.
        w, h = self._pos[2:]
        s = sqrt(w * h)
        self._scale = np.maximum([s, s, w, h], [20., 20., 10., 10.])
        self._measurement_var = (self._scale * (0.05, 0.05, 0.10, 0.10)) ** 2
        self._accel_var = (self._scale * (0.02, 0.02, 0.01, 0.01)) ** 2

    def _bound_size(self):
        # A shrinking box can reach zero during a gap. Stop only the affected
        # size component, preserving translation and the other dimension.
        for i in (2, 3):
            if self._pos[i] <= 1:
                self._pos[i] = 1.
                self._vel[i] = max(0., self._vel[i])

    @property
    def box(self):
        """Current xyxy estimate as a fresh array, without image clipping."""
        x, y, w, h = self._pos
        return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])

    @property
    def uncertainty(self):
        """Standard deviation of either center coordinate, in pixels."""
        return sqrt(self._pp[0])

    def predict(self):
        """Advance one frame with independent random acceleration per axis."""
        self._pos += self._vel
        self._bound_size()
        # F = [[1, 1], [0, 1]], acceleration enters via [1/2, 1].
        self._pp += 2 * self._pv + self._vv + 0.25 * self._accel_var
        self._pv += self._vv + 0.5 * self._accel_var
        self._vv += self._accel_var
        return self.box

    def update(self, box, weak=False):
        """Correct the current frame. Weak boxes have triple the noise SD."""
        residual = _measurement(box) - self._pos
        noise = 9 * self._measurement_var if weak else self._measurement_var
        # Scalar innovations are strictly positive. Use R*K for the posterior
        # position terms to avoid subtracting nearly equal values after gaps.
        innovation = self._pp + noise
        kp, kv = self._pp / innovation, self._pv / innovation
        self._pos += kp * residual
        self._vel += kv * residual
        self._vv = np.maximum(0., self._vv - kv * self._pv)
        self._pp, self._pv = noise * kp, noise * kv
        self._bound_size()
        self._set_noise()
