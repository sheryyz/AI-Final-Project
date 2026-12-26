"""Per-vehicle evidence for the split-screen KITTI validation clips."""
import numpy as np
from trackeval.datasets import Kitti2DBox

from .detection_eval import match_boxes
from .kitti import DATA, OUTPUT, lengths, load_detections
from .strata_detection import OPERATING
from .strata_tracking import _matches


def _positive_boxes(seq, count):
    """Keep original IDs and label order under detection_eval's Car filter."""
    frames = [{} for _ in range(count)]
    for row in (DATA / "gt/label_02" / f"{seq}.txt").read_text().splitlines():
        frame, gid, cls, trunc, occ, _, *rest = row.split()
        if cls == "Car" and float(trunc) <= 0 and int(occ) <= 2:
            boxes = frames[int(frame)]
            if int(gid) in boxes:
                raise ValueError(f"Duplicate GT {gid} in {seq} frame {frame}")
            boxes[int(gid)] = tuple(map(float, rest[:4]))
    return frames


def _matched_boxes(gt, predictions):
    # match_boxes returns scores, not row indices. After thresholding, replace
    # scores on a copy with unique ranks in the same stable descending order.
    # This identifies the exact original box even for equal confidences.
    keep = predictions[predictions[:, 4] >= OPERATING]
    ordered = keep[np.argsort(-keep[:, 4], kind="stable")]
    ranked = ordered.copy()
    ranked[:, 4] = np.arange(len(ordered), 0, -1)
    positive = np.asarray(list(gt.values())).reshape(-1, 4)
    # Ignore regions affect only false positives, never the matched GT rows.
    empty = np.empty((0, 4))
    _, (hits,) = match_boxes([ranked], [(positive, empty, empty)])
    return {gid: tuple(map(float, ordered[-int(rank)])) if np.isfinite(rank) else None
            for gid, rank in zip(gt, hits, strict=True)}


def detection(seq):
    """Return all frames with GT xyxy and matched xyxy+score or None per GT."""
    count = lengths()[seq]
    frames = [{"gt": gt} for gt in _positive_boxes(seq, count)]
    for source in ("yolox", "tiled"):
        pred = load_detections(source, seq, count, full=True)
        for frame, boxes in zip(frames, pred, strict=True):
            frame[source] = _matched_boxes(frame["gt"], boxes)
    return frames


def _original_id(raw, kind, t, box):
    """TrackEval reindexes IDs but retains exact coordinates, as in events.py."""
    indices = np.flatnonzero((raw[kind + "_dets"][t] == box).all(axis=1))
    if len(indices) != 1:
        raise ValueError(f"Ambiguous {kind} geometry in {raw['seq']} frame {t}")
    return int(raw[kind + "_ids"][t][indices[0]])


def track_target(seq, gt_id, start, end):
    """Get the matched tiled_val xyxy+original track ID, inclusive, or None."""
    methods = ("baseline", "both")
    folder = OUTPUT / "runs/tiled_val"
    dataset = Kitti2DBox({"GT_FOLDER": str(folder / "gt"), "TRACKERS_FOLDER": str(folder),
                          "TRACKERS_TO_EVAL": list(methods), "CLASSES_TO_EVAL": ["car"],
                          "PRINT_CONFIG": False, "SPLIT_TO_EVAL": "subset"})
    if not 0 <= start <= end < dataset.seq_lengths[seq]:
        raise ValueError(f"Invalid frame range for {seq}: {start}..{end}")
    frames = {t: dict.fromkeys(methods) for t in range(start, end + 1)}
    for method in methods:
        raw = dataset.get_raw_seq_data(method, seq)
        data = dataset.get_preprocessed_seq_data(raw, "car")
        # CLEAR must see the full scene from frame zero, even for a short clip.
        for t, matches in enumerate(_matches(data)):
            if t > end:
                break
            if t < start or not matches:
                continue
            for gid, box in zip(data["gt_ids"][t], data["gt_dets"][t], strict=True):
                if gid not in matches or _original_id(raw, "gt", t, box) != gt_id:
                    continue
                j, = np.flatnonzero(data["tracker_ids"][t] == matches[gid])
                pred = data["tracker_dets"][t][j]
                frames[t][method] = (*map(float, pred), _original_id(raw, "tracker", t, pred))
                break
    return frames
