"""Run a complete KITTI Car ablation, with independent state per sequence."""
import argparse
import csv
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
from .kitti import DATA, OUTPUT, lengths, load_detections, save_tracks
from .tracker import run

METHODS = ("iou", "baseline", "gate", "adaptive", "both")


def write_table(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate(folder, seqs, methods):
    import trackeval
    # Explicit seqmap permits matched-subset comparisons without touching GT.
    gt = folder / "gt"
    (gt / "label_02").mkdir(exist_ok=True, parents=True)
    for name in seqs:
        shutil.copyfile(DATA / "gt/label_02" / f"{name}.txt", gt / "label_02" / f"{name}.txt")
    (gt / "evaluate_tracking.seqmap.subset").write_text(
        "".join(f"{name} empty 0 {n}\n" for name, n in seqs.items()), encoding="ascii")
    dataset = trackeval.datasets.Kitti2DBox({
        "GT_FOLDER": str(gt), "TRACKERS_FOLDER": str(folder),
        "TRACKERS_TO_EVAL": list(methods), "CLASSES_TO_EVAL": ["car"],
        "PRINT_CONFIG": False, "SPLIT_TO_EVAL": "subset"})
    evaluator = trackeval.Evaluator({
        "PRINT_CONFIG": False, "PRINT_RESULTS": False, "TIME_PROGRESS": False,
        "PLOT_CURVES": False, "OUTPUT_DETAILED": True, "OUTPUT_SUMMARY": True,
        "LOG_ON_ERROR": str(folder / "errors.log")})
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
               trackeval.metrics.Identity({"PRINT_CONFIG": False})]
    results, _ = evaluator.evaluate([dataset], metrics)
    return results[dataset.get_name()]


def metrics_row(result):
    hota = result["HOTA"]
    clear = result["CLEAR"]
    ratios = {k: np.mean(hota[k]) for k in ("HOTA", "DetA", "AssA", "LocA")}
    ratios.update(IDF1=result["Identity"]["IDF1"], MOTA=clear["MOTA"])
    return {**{k: round(float(v) * 100, 4) for k, v in ratios.items()},
            **{k: int(clear[k]) for k in ("IDSW", "Frag", "CLR_TP", "CLR_FP", "CLR_FN")}}


def experiment(source, split, selected, methods):
    seqs = lengths(split)
    if selected:
        if set(selected) - seqs.keys():
            raise ValueError("Selected sequence is outside this split")
        seqs = {k: v for k, v in seqs.items() if k in selected}
    tag = source + "_" + split + ("_" + "-".join(seqs) if selected else "")
    folder = OUTPUT / "runs" / tag
    cache = {s: load_detections(source, s, n, full=split == "val" and not selected)
             for s, n in seqs.items()}
    counts, times = {}, {}
    for variant in methods:
        # One untimed warm-up for library/weight loading; no state is reused.
        run(next(iter(cache.values()))[:4], DATA / "weights", variant)
        for seq, frames in cache.items():
            tic = perf_counter()
            tracks, stats = run(frames, DATA / "weights", variant)
            times[variant, seq] = perf_counter() - tic
            counts[variant, seq] = stats
            save_tracks(folder / variant / "data" / f"{seq}.txt", tracks)
        print(variant, "done", flush=True)
    scores = evaluate(folder, seqs, methods)
    summary, per_seq = [], []
    for variant in methods:
        for seq in [*seqs, "COMBINED_SEQ"]:
            subset = seqs if seq == "COMBINED_SEQ" else [seq]
            agg = {k: sum(counts[variant, s][k] for s in subset)
                   for k in counts[variant, next(iter(seqs))]}
            duration = sum(times[variant, s] for s in subset)
            row = dict(source=source, split=split, method=variant, sequence=seq,
                       **metrics_row(scores[variant][seq]["car"]), **agg,
                       seconds=round(duration, 5), tracking_fps=round(agg["frames"] / duration, 2))
            if seq == "COMBINED_SEQ":
                print(variant, {k: row[k] for k in ("HOTA", "IDF1", "IDSW", "Frag", "tracking_fps")})
                summary.append(row)
            else:
                per_seq.append(row)
    results = OUTPUT / "results" / tag
    write_table(results / "summary.csv", summary)
    write_table(results / "sequences.csv", per_seq)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["permatrack", "yolox", "tiled"], default="permatrack")
    parser.add_argument("--split", choices=["val", "training_minus_val"], default="val")
    parser.add_argument("--seq", nargs="+", help="Sequence IDs (e.g. 0002). Default: whole split.")
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    args = parser.parse_args()
    experiment(args.source, args.split, args.seq, args.methods)


if __name__ == "__main__":
    main()
