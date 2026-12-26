"""Tune only on training_minus_val, then run frozen, independent KITTI ablations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import time

from . import dev_detection, tracker
from .experiment import evaluate, metrics_row, write_table
from .full_detection import cached
from .kitti import DATA, OUTPUT, lengths, load_detections, save_tracks
from .reconnect import Policy, run

DEV = "training_minus_val"
RESULTS = OUTPUT / "results"
RUNS = OUTPUT / "runs"
SELECTION = RESULTS / "reconnect_dev" / "selection.json"
COUNTS = ("tracks_created", "weak_matches", "weak_emitted", "dormant_recoveries",
          "motion_changes")


def grid():
    return {f"w{round(w*100)}_m{round(m*100)}_l{g}": Policy(w, m, g)
            for w, m, g in product((.10, .25), (.50, 1.), (18, 30))}


def rank(row, baseline):
    """Prefer joint improvements, then balance percentage points with switches."""
    wins = (row["HOTA"] >= baseline["HOTA"] and row["IDF1"] >= baseline["IDF1"]
            and row["IDSW"] < baseline["IDSW"])
    score = row["HOTA"] + .5*row["IDF1"] - 5*row["IDSW"]/max(1, baseline["IDSW"])
    return int(wins), round(score, 6), -row["CLR_FP"]


def select(summary):
    by_name = {row["method"]: row for row in summary}
    if (set(by_name) != set(grid()) | {"baseline"} or len(by_name) != len(summary)
            or any(row["split"] != DEV or row["sequence"] != "COMBINED_SEQ"
                   or row["frames"] != 5027 for row in summary)):
        raise ValueError("Selection requires the complete pooled training_minus_val grid")
    winner = max(grid(), key=lambda name: rank(by_name[name], by_name["baseline"]))
    return dict(split=DEV, method=winner, policy=asdict(grid()[winner]),
                rule="Prefer HOTA>=base, IDF1>=base, IDSW<base. Maximize HOTA + 0.5*IDF1 "
                     "- 5*IDSW/max(1,baseline_IDSW), then minimize FP. Stable grid order.")


def variants(policy):
    """All 2^3 ablations plus old method, naive lower threshold and state-only."""
    w, m, g = policy.low, policy.motion, policy.lifetime
    return {"baseline": None, "both": None, "lower_all": policy,
            "weak": Policy(low=w), "motion": Policy(motion=m), "life": Policy(lifetime=g),
            "weak_motion": Policy(w, m), "weak_life": Policy(w, lifetime=g),
            "motion_life": Policy(motion=m, lifetime=g),
            "state_only": replace(policy, emit=False), "full": policy}


def table_hash(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def frozen():
    info = json.loads(SELECTION.read_text(encoding="utf-8"))
    table = SELECTION.with_name("summary.csv")
    with table.open(encoding="utf-8", newline="") as f:
        summary = list(csv.DictReader(f))
    for row in summary:
        for key in ("frames", "IDSW", "CLR_FP"):
            row[key] = int(row[key])
        for key in ("HOTA", "IDF1"):
            row[key] = float(row[key])
    if (not select(summary).items() <= info.items() or info["sequences"] != lengths(DEV)
            or table_hash(table) != info["summary_sha256"]):
        raise ValueError("Incomplete or inconsistent frozen selection")
    return grid()[info["method"]]


@lru_cache(maxsize=2)
def inputs(seq, count):
    return load_detections("tiled", seq, count, full=True)


def one_sequence(folder, seq, count, method, policy):
    frames = inputs(seq, count)
    weights = DATA / "weights"
    if method in ("baseline", "both"):
        tracks, log = tracker.run(frames, weights, method)
    elif method == "lower_all":
        tracks, log = tracker.run(frames, weights, min_score=policy.low)
    else:
        tracks, log = run(frames, weights, policy)
    if len(tracks) != count:
        raise ValueError("Frame count changed")
    save_tracks(folder / method / "data" / f"{seq}.txt", tracks)
    return {k: log.get(k, 0) for k in COUNTS}


def ready_inputs(seqs, dev, wait):
    """Allow inference to overlap with tuning, only on completely saved archives."""
    remaining = dict(seqs)
    versions = set()
    while remaining:
        deadline = time.monotonic() + wait
        while True:
            for seq, count in remaining.items():
                if dev:
                    if not dev_detection.paths_for(seq)[1].is_file():
                        continue
                    info = dev_detection.verify(seq, count)
                else:
                    info = cached(seq, count)
                    if not info:
                        raise FileNotFoundError(f"Restore validation predictions for {seq}")
                versions.add(info)
                if len(versions) != 1:
                    raise ValueError("Mixed prediction backends")
                break
            else:
                if time.monotonic() >= deadline:
                    raise FileNotFoundError(f"Missing predictions for {list(remaining)}")
                time.sleep(2)
                continue
            break
        del remaining[seq]
        yield seq, count


def tables(out, scores, split, seqs, methods, logs):
    pooled, details = [], []
    for name in methods:
        for seq in [*seqs, "COMBINED_SEQ"]:
            total = seq == "COMBINED_SEQ"
            members = seqs if total else [seq]
            counts = {k: sum(logs[s, name][k] for s in members) for k in COUNTS}
            row = dict(source="tiled", split=split, method=name, sequence=seq,
                       frames=sum(seqs[s] for s in members),
                       **metrics_row(scores[name][seq]["car"]), **counts)
            (pooled if total else details).append(row)
        print(name, {k: row[k] for k in ("HOTA", "AssA", "IDF1", "IDSW", "CLR_FP", "CLR_FN")})
    out.mkdir(exist_ok=True, parents=True)
    write_table(out / "sequences.csv", details)
    write_table(out / "summary.csv", pooled)
    return pooled


def experiment(dev, jobs, wait):
    split, tag = (DEV, "reconnect_dev") if dev else ("val", "reconnect_val")
    folder, out = RUNS / tag, RESULTS / tag
    seqs = lengths(split)
    if ((len(seqs), sum(seqs.values())) != ((12, 5027) if dev else (9, 2981))
            or set(lengths("val")) & set(lengths(DEV))):
        raise ValueError("Unexpected or overlapping splits")
    methods = {"baseline": None, **grid()} if dev else variants(frozen())
    print(tag, len(seqs), "sequences", len(methods), "methods", flush=True)
    start = time.monotonic()
    logs = {}
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        for seq, count in ready_inputs(seqs, dev, wait):
            futures = {name: workers.submit(one_sequence, folder, seq, count, name, policy)
                       for name, policy in methods.items()}
            for name, future in futures.items():
                logs[seq, name] = future.result()
            print(f"{seq}: {len(methods)} trackers completed ({time.monotonic()-start:.1f}s)", flush=True)
    scores = evaluate(folder, seqs, methods)
    pooled = tables(out, scores, split, seqs, methods, logs)
    if dev:
        selection = select(pooled)
        selection.update(sequences=seqs, summary_sha256=table_hash(out / "summary.csv"))
        SELECTION.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8", newline="\n")
        print("Frozen on training_minus_val:", selection["method"])
    else:
        (out / "policy.json").write_text(json.dumps(asdict(methods["full"]), indent=2) + "\n",
                                          encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("tune", "validate"))
    parser.add_argument("--jobs", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--wait-seconds", type=int, default=0,
                        help="Wait for each upcoming development sequence during tiled inference")
    args = parser.parse_args()
    experiment(args.action == "tune", args.jobs, args.wait_seconds)
