"""Online C-TWiX extension for KITTI Car at 10 Hz.

Keep the original tracker intact. Each observation can be owned by at most one
track. Only a high-score detection may create an ID. No input is interpolated.
"""
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .motion import Motion
from .tracker import _assign, _filter, _load_stage, _scores

STRONG = .50
NORMAL_GAP = 9  # reference's check-before-increment at 10 Hz and max_age=0.8 s
MAX_WEAK = 40   # require fresh high-score evidence after four seconds


@dataclass(frozen=True)
class Policy:
    # Zero disables one component. A silent low pass updates the state only.
    low: float = 0.
    motion: float = 0.
    lifetime: int = 0
    emit: bool = True

    def __post_init__(self):
        if self.low != 0 and not .1 <= self.low < STRONG:
            raise ValueError("Weak threshold outside stored score range")
        if (not 0 <= self.motion <= 2 or type(self.lifetime) is not int
                or (self.lifetime and self.lifetime <= NORMAL_GAP)):
            raise ValueError("Invalid motion gain or maximum gap")


class Track:
    def __init__(self, identity, t, box, window, motion):
        self.identity = identity
        self.history = deque([(t, box[:4])], maxlen=window)
        self.filter = Motion(box[:4]) if motion else None
        self.high_count = 1
        self.last_high = t
        self.misses = 0

    def add(self, t, box, *, weak=False):
        self.misses = 0
        self.history.appendleft((t, box[:4]))
        if self.filter is not None:
            self.filter.update(box[:4], weak=weak)
        if not weak:
            self.high_count += 1
            self.last_high = t

    def limit(self, maximum):
        if not maximum:
            return NORMAL_GAP
        if self.high_count < 2:
            return 3
        if self.high_count < 5:
            return NORMAL_GAP
        return maximum


def geometry(predicted, boxes):
    """Pairwise IoU, scale-normalized center agreement and size agreement."""
    p = np.asarray(predicted, dtype=float)[:, None, :4]
    q = np.asarray(boxes, dtype=float)[None, :, :4]
    a = np.maximum(1., p[:, :, 2:] - p[:, :, :2])
    b = np.maximum(1., q[:, :, 2:] - q[:, :, :2])
    span = np.minimum(p[:, :, 2:], q[:, :, 2:]) - np.maximum(p[:, :, :2], q[:, :, :2])
    area = np.maximum(0., span).prod(axis=2)
    iou = area / (a.prod(axis=2) + b.prod(axis=2) - area)
    offset = ((p[:, :, :2] - q[:, :, :2]) + (p[:, :, 2:] - q[:, :, 2:])) / (a + b)
    center = np.exp(-4 * np.square(offset).sum(axis=2))
    size = (np.minimum(a, b) / np.maximum(a, b)).prod(axis=2)
    return iou, center, size


def fuse(scores, tracks, boxes, gain, *, gap_support=False):
    """A soft correction. Confidence decays when extrapolation is uncertain."""
    prediction = np.array([tr.filter.box for tr in tracks])
    iou, center, size = geometry(prediction, boxes)
    support = .55 * iou + .3 * center + .15 * size
    scale = np.sqrt(np.maximum(1., prediction[:, 2:] - prediction[:, :2]).prod(axis=1))
    sigma = np.array([tr.filter.uncertainty for tr in tracks])
    maturity = np.array([min(1., .5 + tr.high_count / 6) for tr in tracks])
    trust = maturity / (1 + 2 * sigma / scale)
    correction = gain * trust[:, None] * (2 * support - .8)
    if gap_support:
        # Follow-up only. During a gap the constant-velocity model can drift.
        # Let a good forecast add support, but never veto on drift alone.
        missed = np.array([tr.misses > 0 for tr in tracks])
        correction[missed] = np.maximum(0., correction[missed])
    return scores + correction


def reconnect_pairs(tracks, boxes, *, dormant=False):
    """Conservative one-to-one assignment after the two high-score stages.

    For weak observations compare the forecast with actual candidates, allowing
    stationary cars to fall back to the latest measurement during a gap.
    For dormant tracks require stronger overlap and a high-score candidate.
    """
    if not len(tracks) or not len(boxes):
        return []
    latest = np.array([tr.history[0][1] for tr in tracks])
    iou, _, size = geometry(latest, boxes)
    if tracks[0].filter is not None:
        predicted = np.array([tr.filter.box for tr in tracks])
        overlap, _, shape = geometry(predicted, boxes)
        use = overlap > .9 * iou
        iou = np.maximum(overlap, .9 * iou)
        size = np.where(use, shape, size)
    # A single accidental hit or a long gap needs closer spatial agreement.
    floors = np.array([.53 if dormant else .25 + .15 * (tr.high_count == 1)
                       + .12 * min(1., tr.misses / 5) for tr in tracks])[:, None]
    legal = (iou >= floors) & (size >= (.55 if dormant else .40))
    weight = .80 * iou + .10 * size + .10 * boxes[:, 4][None, :]
    return _assign(np.where(legal, weight, -1.), 0., gate=True)


def run(frames, weights, policy, *, gap_support=False):
    """Consume the same YOLOX-S full-tile arrays as tracker.run, in order."""
    import torch
    torch.set_num_threads(1)
    stages = []
    for key, theta in (("sta", .4), ("lta", -.6)):
        directory = Path(weights).resolve() / f"r{key}/KITTIMOT/twix_{key}_kittimot_half"
        stages.append((_load_stage(directory, 10.), theta))
    window = max(model[1] for model, _ in stages)
    active, result = [], []
    stats = dict(tracks_created=0, high_boxes=0, weak_matches=0, weak_emitted=0,
                 dormant_recoveries=0, motion_changes=0)
    for t, raw in enumerate(frames):
        eligible = _filter(raw, policy.low or STRONG, 128)
        high = eligible[eligible[:, 4] >= STRONG]
        low = eligible[eligible[:, 4] < STRONG]
        ids = np.zeros(len(high), dtype=int)
        stats["high_boxes"] += len(high)
        if policy.motion:
            for tr in active:
                tr.filter.predict()
        # Long-missing tracks cannot displace tracks in the normal cascade.
        pending = [tr for tr in active if tr.misses <= NORMAL_GAP]
        dormant = [tr for tr in active if tr.misses > NORMAL_GAP]
        for model, threshold in stages:
            free = np.flatnonzero(ids == 0)
            if not pending or not len(free):
                break
            boxes = high[free]
            scores = _scores(model, pending, boxes, t, 10.)
            if not np.isfinite(scores).all():
                raise ArithmeticError(f"Invalid TWiX scores at frame {t}")
            adjusted = (fuse(scores, pending, boxes, policy.motion, gap_support=gap_support)
                        if policy.motion else scores)
            pairs = _assign(adjusted, threshold)
            if policy.motion and pairs != _assign(scores, threshold):
                stats["motion_changes"] += 1
            for i, j in pairs:
                pending[i].add(t, boxes[j])
                ids[free[j]] = pending[i].identity
            pending = [tr for tr in pending if tr.history[0][0] != t]

        free = np.flatnonzero(ids == 0)
        for i, j in reconnect_pairs(dormant, high[free], dormant=True):
            tr = dormant[i]
            tr.add(t, high[free[j]])
            ids[free[j]] = tr.identity
            stats["dormant_recoveries"] += 1

        weak_rows = []
        if policy.low and len(low) and pending:
            allowed = [tr for tr in pending if t - tr.last_high <= MAX_WEAK]
            for i, j in reconnect_pairs(allowed, low):
                tr = allowed[i]
                tr.add(t, low[j], weak=True)
                stats["weak_matches"] += 1
                if policy.emit:
                    weak_rows.append([*low[j], tr.identity])
                    stats["weak_emitted"] += 1

        for tr in active:
            if tr.history[0][0] < t:
                tr.misses += 1
        active = [tr for tr in active if tr.misses <= tr.limit(policy.lifetime)]
        for k in np.flatnonzero(ids == 0):
            if t and high[k, 4] <= STRONG:
                continue
            stats["tracks_created"] += 1
            ids[k] = stats["tracks_created"]
            active.append(Track(int(ids[k]), t, high[k], window, policy.motion))
        emitted = np.column_stack((high, ids))[ids > 0]
        if weak_rows:
            emitted = np.vstack((emitted, weak_rows))
        result.append(emitted)
    return result, stats
