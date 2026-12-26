"""Audit inputs, primary metrics, original ID switches and endpoint continuity."""
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import json

import numpy as np
from trackeval.datasets import Kitti2DBox

from . import strata_tracking
from .comparison_data import _original_id
from .events import trace
from .experiment import write_table
from .kitti import lengths, load_detections
from .reconnect_experiment import RUNS, RESULTS, frozen, variants
from .tracker import _filter

TAG = "reconnect_val"
TABLE = RESULTS / TAG
TRACKS = RUNS / TAG


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, error):
    if not condition:
        raise ValueError(error)


def references(methods):
    rows = {}
    for name in ("sequences.csv", "summary.csv"):
        for row in read(TABLE / name):
            key = row["method"], row["sequence"]
            check(key not in rows and row["source"] == "tiled" and row["split"] == "val", key)
            rows[key] = row
        for prev in read(RESULTS / "tiled_val" / name):
            if prev["method"] in ("baseline", "both"):
                current = rows[prev["method"], prev["sequence"]]
                for key in current.keys() & prev.keys():
                    check(current[key] == prev[key], f"Reference drift: {key}, {prev}")
    check(set(rows) == {(m, s) for m in methods for s in [*lengths(), "COMBINED_SEQ"]},
          "Incomplete method/sequence table")
    for m in methods:
        for key in ("CLR_TP", "CLR_FN", "CLR_FP", "IDSW", "Frag", "weak_matches", "weak_emitted",
                    "tracks_created", "motion_changes", "dormant_recoveries", "frames"):
            check(sum(int(rows[m, s][key]) for s in lengths()) == int(rows[m, "COMBINED_SEQ"][key]),
                  (m, key))
    return rows


def key_of(box):
    return (*(f"{x:.4f}" for x in box[:4]), f"{box[4]:.6f}")


def check_tracks(seq, count, methods, refs):
    # Check detections after rounding in the same way as save_tracks.
    frames = load_detections("tiled", seq, count, full=True)
    possible = [{key_of(b): float(b[4]) for b in _filter(frame, .1, 128)}
                for frame in frames]
    strong = {(t, k) for t, boxes in enumerate(possible) for k, score in boxes.items() if score > .5}
    high_ids = {}
    for method, policy in methods.items():
        used, seen, keys, strong_ids = set(), set(), set(), {}
        weak = 0
        previous = -1
        for line in (TRACKS / method / "data" / f"{seq}.txt").read_text().splitlines():
            row = line.split()
            t, ident = map(int, row[:2])
            k = (*row[6:10], row[17])
            context = (seq, method, t, ident)
            check(previous <= t < count and ident > 0 and (t, ident) not in used, context)
            check(k in possible[t] and (t, k) not in keys, context)
            score = possible[t][k]
            if score < .5:
                check(policy and policy.low and score >= policy.low and policy.emit, context)
                check(method == "lower_all" or ident in seen, context)
                weak += 1
            else:
                strong_ids[t, k] = ident
            keys.add((t, k))
            seen.add(ident)
            used.add((t, ident))
            previous = t
        ref = refs[method, seq]
        check(strong <= keys, (method, seq, "strong boxes dropped"))
        check(len(seen) == int(ref["tracks_created"]), (method, seq, "birth count"))
        if method != "lower_all":
            check(weak == int(ref["weak_emitted"]), (method, seq, "weak detections"))
        if method in ("state_only", "full", "baseline"):
            high_ids[method] = strong_ids
    check(high_ids["state_only"] == high_ids["full"], f"{seq}: weak output altered strong IDs")
    check(high_ids["baseline"].keys() == high_ids["full"].keys(), f"{seq}: different strong boxes")


def associations(dataset, seq, method):
    raw = dataset.get_raw_seq_data(method, seq)
    data = dataset.get_preprocessed_seq_data(raw, "car")
    by_gt = defaultdict(dict)
    for t, matched in enumerate(strata_tracking._matches(data)):
        for i, gid in enumerate(data["gt_ids"][t]):
            if gid not in matched:
                continue
            j, = np.flatnonzero(data["tracker_ids"][t] == matched[gid])
            original = _original_id(raw, "gt", t, data["gt_dets"][t][i])
            tid = _original_id(raw, "tracker", t, data["tracker_dets"][t][j])
            by_gt[original][t] = tid
    return by_gt


def anchor_rows(dataset, seq):
    """Compare exactly the same GT endpoints, even when extra boxes fill a gap.

    Keep all original switches and all newly broken pairs. Shifting a switch
    by a few frames can create both kinds of row. Neither count replaces IDSW.
    """
    old = associations(dataset, seq, "baseline")
    new = associations(dataset, seq, "full")
    for gid, history in sorted(old.items()):
        times = list(history)
        for p, q in zip(times, times[1:]):
            switched = history[p] != history[q]
            after = new[gid]
            chain = [after[t] for t in range(p, q + 1) if t in after]
            if p not in after or q not in after:
                status = "missing_endpoint"
            elif len(set(chain)) == 1:
                if not switched:
                    continue
                status = "stable"
            else:
                status = "still_switch" if switched else "new_switch"
            yield dict(sequence=seq, gt_id=gid, previous_frame=p, frame=q, missing_frames=q-p-1,
                       previous_id=history[p], current_id=history[q], baseline_switch=int(switched),
                       full_previous=after.get(p, ""), full_current=after.get(q, ""),
                       full_matched=len(chain), status=status)


def audit():
    policy = frozen()
    check(json.loads((TABLE / "policy.json").read_text()) == asdict(policy), "Frozen policy changed")
    methods = variants(policy)
    refs = references(methods)
    dataset = Kitti2DBox({"GT_FOLDER": str(TRACKS / "gt"), "TRACKERS_FOLDER": str(TRACKS),
                          "TRACKERS_TO_EVAL": list(methods), "CLASSES_TO_EVAL": ["car"],
                          "PRINT_CONFIG": False, "SPLIT_TO_EVAL": "subset"})
    events, anchors = [], []
    for seq, count in lengths().items():
        check_tracks(seq, count, methods, refs)
        for method in methods:
            changes = list(trace(dataset, method, seq))
            check(len(changes) == int(refs[method, seq]["IDSW"]), (method, seq, "IDSW"))
            events.extend(changes)
        comparisons = list(anchor_rows(dataset, seq))
        check(sum(x["baseline_switch"] for x in comparisons) == int(refs["baseline", seq]["IDSW"]),
              (seq, "switch endpoints"))
        anchors.extend(comparisons)
    groups = list(strata_tracking.analyze("tiled", run=TAG, methods=methods))
    write_table(TABLE / "switches.csv", events)
    write_table(TABLE / "anchors.csv", anchors)
    write_table(TABLE / "tracking.csv", groups)
    print("Original switch intervals:", Counter(x["status"] for x in anchors if x["baseline_switch"]))
    print(f"Checked {len(methods)} configurations, {len(groups)} strata, {len(events)} switches.")


if __name__ == "__main__":
    audit()
