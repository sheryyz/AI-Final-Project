"""Trace identity switches using TrackEval's KITTI preprocessing and CLEAR rule."""
import argparse
import csv
import re
import numpy as np
from scipy.optimize import linear_sum_assignment
from trackeval.datasets import Kitti2DBox

from .kitti import OUTPUT
from .experiment import write_table


def trace(dataset, method, seq):
    raw = dataset.get_raw_seq_data(method, seq)
    data = dataset.get_preprocessed_seq_data(raw, "car")
    last, previous = {}, {}
    for frame, (gids, tids, sim) in enumerate(zip(data["gt_ids"], data["tracker_ids"],
                                                 data["similarity_scores"])):
        if not len(gids) or not len(tids):
            continue
        # Same identity continuity priority as TrackEval CLEAR.eval_sequence.
        old = np.asarray([previous.get(gid, -1) for gid in gids])
        scores = sim + 1000 * (old[:, None] == tids[None])
        scores[sim < 0.5 - np.finfo(float).eps] = 0
        rows, cols = linear_sum_assignment(-scores)
        previous = {}
        for i, j in zip(rows, cols):
            if scores[i, j] <= 0:
                continue
            g, t = gids[i], tids[j]
            previous[g] = t
            # Preprocessing reindexes IDs but never changes box coordinates.
            def original(kind, index):
                box = data[kind + "_dets"][frame][index]
                match = np.flatnonzero((raw[kind + "_dets"][frame] == box).all(axis=1))
                if len(match) != 1:
                    raise ValueError(f"Ambiguous geometry, {seq} frame {frame}")
                return int(raw[kind + "_ids"][frame][match[0]])
            tid = original("tracker", j)
            if g in last and last[g][0] != t:
                _, before, prior_frame = last[g]
                yield dict(method=method, sequence=seq, gt_id=original("gt", i),
                           previous_frame=prior_frame, frame=frame, previous_id=before,
                           current_id=tid, missing_frames=frame-prior_frame-1)
            last[g] = t, tid, frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="permatrack_val")
    args = parser.parse_args()
    if not re.fullmatch(r"permatrack_val|(?:yolox|tiled)_val(?:_[0-9]{4})?", args.run):
        parser.error("Expected permatrack_val, yolox_val or tiled_val with optional sequence")
    folder = OUTPUT / "runs" / args.run
    results = OUTPUT / "results" / args.run
    with (results / "summary.csv").open() as f:
        counts = {r["method"]: int(r["IDSW"]) for r in csv.DictReader(f)}
    dataset = Kitti2DBox({"GT_FOLDER": str(folder / "gt"), "TRACKERS_FOLDER": str(folder),
                         "TRACKERS_TO_EVAL": list(counts), "CLASSES_TO_EVAL": ["car"],
                         "PRINT_CONFIG": False, "SPLIT_TO_EVAL": "subset"})
    events = []
    for method, expected in counts.items():
        current = [e for s in dataset.seq_list for e in trace(dataset, method, s)]
        if len(current) != expected:
            raise ValueError(f"{method} reconstructed {len(current)}, TrackEval reported {expected}")
        events.extend(current)
        print(method, len(current))
    table = results / "switches.csv"
    if events:
        write_table(table, events)
    else:
        table.write_text("method,sequence,gt_id,previous_frame,frame,previous_id,current_id,missing_frames\n", encoding="ascii")


if __name__ == "__main__":
    main()
