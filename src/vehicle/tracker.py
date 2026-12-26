"""Online, car-only KITTI reproduction of C-TWiX and two association ablations.

Reference control flow and defaults: Guepardow/TWiX, script/c-twix_KT.sh
and src/tracker/c-twix.py at 3cff9cce39fe77eca78c2a2662aa655cd3215e7c
(Mehdi Miah, MIT, see vendor/LICENSE). Inference uses float32 on CPU.
"""

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class _Track:
    identity: int
    history: deque  # (frame index, xyxy) observations, newest first
    age: float = 0.0  # seconds since last detection


@lru_cache(maxsize=4)
def _load_stage(directory: Path, fps: float):
    import torch
    import yaml

    from .vendor.twix import TWiX

    # The original args.json is YAML, despite its extension.
    cfg = yaml.safe_load((directory / "args.json").read_text(encoding="utf-8"))
    options = ("d_model", "nhead", "dim_feedforward", "num_layers", "dropout", "inter_pair")
    model = TWiX(**{k: cfg[k] for k in options}, device="cpu")
    state = torch.load(directory / "best_weights.pth.tar", weights_only=True, map_location="cpu")
    model.load_state_dict(state["state_dict"])
    window = cfg["WP"]
    length = int(float(window[:-1]) * fps) if window.endswith("s") else int(window[:-1])
    return model.eval(), max(1, length)


def _scores(stage, tracks, boxes, frame, fps):
    import torch

    model, length = stage
    # NaNs mark missing observations. A track with a gap retains its true
    # timestamps; never replace missing boxes with zero coordinates.
    past = np.full((length, len(tracks), 4), np.nan, dtype=np.float32)
    times = np.full((length, len(tracks), 1), np.nan, dtype=np.float32)
    for col, track in enumerate(tracks):
        for row, (t, xyxy) in enumerate(track.history):
            if row == length:
                break
            past[row, col] = xyxy
            times[row, col, 0] = t

    with torch.inference_mode():
        return model(
            torch.from_numpy(past),
            torch.from_numpy(times),
            torch.from_numpy(boxes[None, :, :4]),
            torch.full((1, len(boxes), 1), float(frame)),
            fps=torch.tensor(fps),
        ).numpy()


def _iou(tracks, boxes):
    """Pairwise IoU using the inclusive pixel convention of the original Box."""
    previous = np.array([t.history[0][1] for t in tracks], dtype=np.float64)
    current = boxes[:, :4].astype(np.float64)
    lo = np.maximum(previous[:, None, :2], current[:, :2])
    hi = np.minimum(previous[:, None, 2:], current[:, 2:])
    overlap = np.maximum(0, hi - lo + 1).prod(axis=2)
    a = (previous[:, 2:] - previous[:, :2] + 1).prod(axis=1)
    b = (current[:, 2:] - current[:, :2] + 1).prod(axis=1)
    return overlap / (a[:, None] + b - overlap)


def _assign(scores, threshold, gate=False):
    """Return (track, detection) indices. The gate allows an unmatched row."""
    excess = scores - threshold
    if gate:
        # A. Maximize total surplus over threshold. A dummy costs zero;
        # forbidden edges cost infinity and cannot displace useful edges.
        cost = np.where(excess > 0, -excess, np.inf)
        cost = np.column_stack((cost, np.zeros((len(scores), len(scores)))))
        rows, cols = linear_sum_assignment(cost)
        return [(i, j) for i, j in zip(rows, cols) if j < scores.shape[1]]

    rows, cols = linear_sum_assignment(1 - scores)
    return [(i, j) for i, j in zip(rows, cols) if excess[i, j] > 0]


def _ambiguity(scores, axis, margin):
    """1 at a tie, 0 for an isolated candidate or a sufficiently clear lead."""
    if scores.shape[axis] < 2:
        return np.zeros(scores.shape[1 - axis])
    best, second = np.sort(np.moveaxis(scores, axis, 0), axis=0)[-2:][::-1]
    return np.clip(1 - (best - second) / margin, 0, 1)


def _thresholds(scores, ages, theta, max_age, margin, penalty):
    # B. Competition for a detection (columns) or for an ID (rows).
    # Only a track with missed frames receives a stiffer second-stage test.
    row = _ambiguity(scores, 1, margin)
    col = _ambiguity(scores, 0, margin)
    age = np.clip(ages / max(max_age, 1e-8), 0, 1)
    return theta + penalty * age[:, None] * np.maximum(row[:, None], col)


def _filter(raw, min_score, min_area):
    boxes = np.asarray(raw, dtype=np.float32)
    if not boxes.size:
        return np.empty((0, 5), dtype=np.float32)
    if boxes.ndim != 2 or boxes.shape[1] != 5 or not np.isfinite(boxes).all():
        raise ValueError("Expected a finite (N, 5) array of x1, y1, x2, y2, score")
    spans = boxes[:, 2:4] - boxes[:, :2]
    if (spans < 0).any():
        raise ValueError("Invalid detection coordinates, expected x2 >= x1 and y2 >= y1")
    return boxes[((spans + 1).prod(axis=1) >= min_area) & (boxes[:, 4] >= min_score)]


def run(frames, weights, variant="baseline", *, fps=10.0, min_score=0.5,
        min_area=128, theta1=0.4, theta2=-0.6, max_age=0.8,
        iou_threshold=0.15, margin=0.25, penalty=0.6):
    """Run one sequence of car detections, including frames without detections.

    Input arrays contain original-pixel [x1,y1,x2,y2,score] rows. Output
    arrays append an ID and preserve detection order. No interpolation.
    Each call resets all state except the read-only pretrained models.
    """
    if variant not in {"iou", "baseline", "gate", "adaptive", "both"}:
        raise ValueError(f"Unknown tracker variant: {variant}")
    if not (fps > 0 and max_age >= 0 and margin > 0 and penalty >= 0):
        raise ValueError("Invalid fps, max_age, margin or penalty")

    is_iou = variant == "iou"
    gate = variant in {"gate", "both"}
    adaptive = variant in {"adaptive", "both"}
    if is_iou:
        stages = [(None, iou_threshold)]
        history_length = 1
    else:
        import torch
        torch.set_num_threads(1)
        stages = []
        for key, threshold in (("sta", theta1), ("lta", theta2)):
            directory = Path(weights).resolve() / f"r{key}" / "KITTIMOT" / f"twix_{key}_kittimot_half"
            stages.append((_load_stage(directory, fps), threshold))
        history_length = max(stage[1] for stage, _ in stages)

    active = {}
    outputs = []
    stats = dict(frames=0, detections=0, tracks_created=0, stage1_matches=0,
                 stage2_matches=0, gap_reconnections=0, adaptive_pairs=0,
                 adaptive_changes=0, gate_changes=0)
    for frame, raw in enumerate(frames):
        boxes = _filter(raw, min_score, min_area)
        stats["frames"] += 1
        stats["detections"] += len(boxes)
        ids = np.zeros(len(boxes), dtype=int)
        unmatched = list(active.values())

        for step, (stage, theta) in enumerate(stages, start=1):
            indices = np.flatnonzero(ids == 0)
            if not unmatched or not len(indices):
                break
            candidates = boxes[indices]
            scores = (_iou(unmatched, candidates) if is_iou else
                      _scores(stage, unmatched, candidates, frame, fps))
            if not np.isfinite(scores).all():
                raise ArithmeticError(f"Non-finite affinity in frame {frame}, stage {step}")
            threshold = theta
            if adaptive and step == 2:
                ages = np.array([t.age for t in unmatched])
                threshold = _thresholds(scores, ages, theta, max_age, margin, penalty)
                stats["adaptive_pairs"] += int(np.count_nonzero(threshold > theta))
            pairs = _assign(scores, threshold, gate)
            if gate and pairs != _assign(scores, threshold):
                stats["gate_changes"] += 1
            if adaptive and step == 2 and pairs != _assign(scores, theta, gate):
                stats["adaptive_changes"] += 1
            stats[f"stage{step}_matches"] += len(pairs)
            for i, j in pairs:
                t = unmatched[i]
                k = indices[j]
                ids[k] = t.identity
                stats["gap_reconnections"] += int(t.age > 0)
                t.history.appendleft((frame, boxes[k, :4]))
                t.age = 0.0
            matched = {i for i, _ in pairs}
            unmatched = [t for i, t in enumerate(unmatched) if i not in matched]

        for t in unmatched:
            # The reference checks the previous age BEFORE incrementing it.
            if is_iou or t.age > max_age:
                del active[t.identity]
            else:
                t.age += 1 / fps

        for k in np.flatnonzero(ids == 0):
            # Author's strict threshold for births except at initialization.
            if frame and not is_iou and boxes[k, 4] <= min_score:
                continue
            stats["tracks_created"] += 1
            identity = stats["tracks_created"]
            active[identity] = _Track(identity, deque([(frame, boxes[k, :4])], history_length))
            ids[k] = identity

        outputs.append(np.column_stack((boxes, ids))[ids > 0])
    return outputs, stats
