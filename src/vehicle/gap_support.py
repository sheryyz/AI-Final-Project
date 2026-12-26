"""Exploratory follow-up after the main ablation, without a parameter search."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json

from trackeval.datasets import Kitti2DBox

from . import reconnect, strata_tracking
from .events import trace
from .experiment import evaluate, write_table
from .kitti import DATA, lengths, load_detections, save_tracks
from .reconnect_experiment import (DEV, RESULTS, RUNS, frozen, ready_inputs, tables)


METHODS = ("support", "support_state")


def track(seq, count, folder, policy):
    frames = load_detections("tiled", seq, count, full=True)
    tracks, stats = reconnect.run(frames, DATA / "weights", policy, gap_support=True)
    strong = [boxes[boxes[:, 4] >= reconnect.STRONG] for boxes in tracks]
    if sum(len(x) - len(y) for x, y in zip(tracks, strong)) != stats["weak_emitted"]:
        raise ValueError(f"Inconsistent weak detections: {seq}")
    for name, values in zip(METHODS, (tracks, strong)):
        save_tracks(folder / name / "data" / f"{seq}.txt", values)
    return stats


def evaluate_split(dev, policy):
    split, tag = (DEV, "gap_support_dev") if dev else ("val", "gap_support_val")
    folder, out = RUNS / tag, RESULTS / tag
    seqs = lengths(split)
    logs = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures = {s: pool.submit(track, s, n, folder, policy) for s, n in ready_inputs(seqs, dev, 0)}
        for s, future in futures.items():
            stats = future.result()
            logs[s, "support"] = stats
            logs[s, "support_state"] = dict(stats, weak_emitted=0)
            print(split, s, "done", flush=True)
    scores = evaluate(folder, seqs, METHODS)
    rows = tables(out, scores, split, seqs, METHODS, logs)
    (out / "policy.json").write_text(json.dumps(dict(**asdict(policy), gap_support=True,
        exploratory=True), indent=2) + "\n", encoding="utf-8", newline="\n")
    dataset = Kitti2DBox({"GT_FOLDER": str(folder / "gt"), "TRACKERS_FOLDER": str(folder),
                          "TRACKERS_TO_EVAL": list(METHODS), "CLASSES_TO_EVAL": ["car"],
                          "PRINT_CONFIG": False, "SPLIT_TO_EVAL": "subset"})
    events = []
    for row in rows:
        changes = [x for seq in seqs for x in trace(dataset, row["method"], seq)]
        if len(changes) != row["IDSW"]:
            raise ValueError(f"Failed to reconcile {tag} / {row['method']}")
        events.extend(changes)
        print(row["method"], "after gap", sum(x["missing_frames"] > 0 for x in changes))
    write_table(out / "switches.csv", events)
    if not dev:
        groups = list(strata_tracking.analyze("tiled", run=tag, methods=METHODS))
        write_table(out / "tracking.csv", groups)


if __name__ == "__main__":
    selected = frozen()
    evaluate_split(True, selected)
    evaluate_split(False, selected)
