"""Full-frame CLEAR assignments attributed to the current KITTI Car annotation.

Each observation contributes to the total, both marginals and its joint cell.
Rates use pooled counts. Predictions without a GT match have no such stratum.
"""
import argparse
from collections import Counter
import csv

import numpy as np
from scipy.optimize import linear_sum_assignment
from trackeval.datasets import Kitti2DBox

from .experiment import METHODS, write_table
from .kitti import OUTPUT, lengths
from .strata import GROUPS, groups


SOURCES = ("permatrack", "yolox", "tiled")
TOTAL = ("ALL", "ALL")
COMBINED = "COMBINED_SEQ"


def _occlusions(dataset, raw, data):
    """Restore GT metadata after TrackEval's Car filtering and ID relabelling.

    TrackEval 1.3 retains the rows in order and remaps sorted eligible IDs
    to 0..N-1. Check both invariants rather than joining on coordinates alone.
    """
    masks = [
        (classes == dataset.class_name_to_class_id["car"])
        & (extra["truncation"] <= dataset.max_truncation)
        & (extra["occlusion"] <= dataset.max_occlusion)
        for classes, extra in zip(raw["gt_classes"], raw["gt_extras"], strict=True)
    ]
    kept = [ids[mask] for ids, mask in zip(raw["gt_ids"], masks, strict=True)]
    original_ids = np.unique(np.concatenate(kept))
    for t, mask in enumerate(masks):
        if not (np.array_equal(original_ids[data["gt_ids"][t]], kept[t])
                and np.array_equal(raw["gt_dets"][t][mask], data["gt_dets"][t])):
            raise ValueError(f"GT alignment failed in {data['seq']} frame {t}")
        yield raw["gt_extras"][t]["occlusion"][mask]


def _matches(data):
    """Yield each frame's GT id -> tracker id map, preserving CLEAR continuity."""
    previous = {}
    eps = np.finfo(float).eps
    for gids, tids, sim in zip(data["gt_ids"], data["tracker_ids"],
                               data["similarity_scores"], strict=True):
        if not len(gids) or not len(tids):
            # TrackEval does not clear its continuity state on this early exit.
            yield {}
            continue
        last = np.array([previous.get(g, -1) for g in gids])
        scores = sim + 1000 * (last[:, None] == tids[None])
        scores[sim < 0.5 - eps] = 0
        rows, cols = linear_sum_assignment(-scores)
        previous = {gids[i]: tids[j] for i, j in zip(rows, cols) if scores[i, j] > eps}
        yield previous


def count_sequence(data, occlusions):
    """Attribute switches to the destination observation, including after gaps."""
    counts = {group: Counter() for group in GROUPS}
    last = {}
    for t, (matches, occ) in enumerate(zip(_matches(data), occlusions, strict=True)):
        rows = zip(data["gt_ids"][t], data["gt_dets"][t], occ, strict=True)
        for gid, box, occlusion in rows:
            hit = gid in matches
            switched = gap = False
            if hit:
                if gid in last:
                    old_id, old_frame = last[gid]
                    switched = matches[gid] != old_id
                    gap = t - old_frame > 1
                last[gid] = matches[gid], t
            for group in groups(int(occlusion), float(box[3] - box[1])):
                c = counts[group]
                c["gt"] += 1
                c["matched"] += int(hit)
                c["idsw"] += int(switched)
                c["rematched_after_gap"] += int(gap)
                c["idsw_after_gap"] += int(gap and switched)
    return counts


def _row(source, method, sequence, group, counts):
    gt, matched, idsw = (counts[key] for key in ("gt", "matched", "idsw"))
    return dict(source=source, method=method, sequence=sequence,
                occlusion=group[0], height=group[1], gt=gt, matched=matched,
                missed=gt - matched, idsw=idsw,
                recall=round(100 * matched / gt, 4) if gt else "",
                idsw_per_1000=round(1000 * idsw / matched, 4) if matched else "",
                rematched_after_gap=counts["rematched_after_gap"],
                idsw_after_gap=counts["idsw_after_gap"])


def _check(counts, reference):
    expected = tuple(int(reference[key]) for key in ("CLR_TP", "CLR_FN", "IDSW"))
    actual = counts["matched"], counts["gt"] - counts["matched"], counts["idsw"]
    if expected != actual:
        key = (reference["source"], reference["method"], reference["sequence"])
        raise ValueError(f"{key}: TP, FN, IDSW {actual} disagree with TrackEval {expected}")


def analyze(source, *, run=None, methods=METHODS):
    run = run or f"{source}_val"
    folder = OUTPUT / "runs" / run
    refs = {}
    for name in ("sequences.csv", "summary.csv"):
        with (OUTPUT / "results" / run / name).open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["source"] != source or row["split"] != "val":
                    raise ValueError(f"Unexpected source or split in {run}/{name}")
                refs[row["method"], row["sequence"]] = row
    dataset = Kitti2DBox({"GT_FOLDER": str(folder / "gt"), "TRACKERS_FOLDER": str(folder),
                         "TRACKERS_TO_EVAL": list(methods), "CLASSES_TO_EVAL": ["car"],
                         "PRINT_CONFIG": False, "SPLIT_TO_EVAL": "subset"})
    if dataset.seq_lengths != lengths("val"):
        raise ValueError(f"{run} did not use the complete validation split")
    for method in methods:
        combined = {group: Counter() for group in GROUPS}
        for seq in dataset.seq_list:
            raw = dataset.get_raw_seq_data(method, seq)
            data = dataset.get_preprocessed_seq_data(raw, "car")
            counts = count_sequence(data, _occlusions(dataset, raw, data))
            _check(counts[TOTAL], refs[method, seq])
            for group, c in counts.items():
                combined[group].update(c)
                yield _row(source, method, seq, group, c)
        _check(combined[TOTAL], refs[method, COMBINED])
        for group, c in combined.items():
            yield _row(source, method, COMBINED, group, c)
        print(source, method, dict(combined[TOTAL]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES)
    args = parser.parse_args()
    rows = [row for source in dict.fromkeys(args.sources) for row in analyze(source)]
    write_table(OUTPUT / "results/strata/tracking.csv", rows)


if __name__ == "__main__":
    main()
