"""Build the self-contained KITTI validation explorer from measured CSV tables."""
import csv
import json
from pathlib import Path

from .strata import GROUPS


OUTPUT = Path(__file__).resolve().parents[2] / "outputs"
SOURCES = ("tiled", "yolox", "permatrack")
METHODS = ("baseline", "gate", "adaptive", "both", "iou")
ALL = "COMBINED_SEQ"


def _table(path, *keys):
    rows = {}
    paths = (path,) if path.suffix else (path / "summary.csv", path / "sequences.csv")
    for file in paths:
        with file.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                key = tuple(row[k] for k in keys)
                if key in rows:
                    raise ValueError(f"Duplicate row in {file}: {key}")
                rows[key] = row
    return rows


def _ints(row, *names):
    return [int(row[name]) for name in names]


def _validate(ok, *context):
    if not ok:
        raise ValueError(f"Inconsistent tables for {context}")


def payload(results: Path):
    """Keep counts exact. The page forms ratios only for nonzero denominators."""
    detection = _table(results / "detection_val", "sequence", "source")
    summary = {s: _table(results / f"{s}_val", "sequence", "method") for s in SOURCES}
    folder = results / "strata"
    axes = ("occlusion", "height")
    paired = _table(folder / "paired.csv", "sequence", *axes)
    det = _table(folder / "detection.csv", "sequence", "source", *axes)
    trk = _table(folder / "tracking.csv", "sequence", "source", "method", *axes)
    sequences = sorted({seq for seq, _ in detection} - {ALL})
    _validate(len(sequences) == 9 and all(len(s) == 4 and s.isdigit() for s in sequences),
              "Expected nine KITTI validation sequences", sequences)

    records = {}
    for seq in (ALL, *sequences):
        frames = int(detection[seq, "tiled"]["frames"])
        case = records[seq] = {"frames": frames, "pairs": []}
        for group in GROUPS:
            pair = paired[seq, *group]
            parts = _ints(pair, "both", "recovered", "lost", "neither")
            _validate(sum(parts) == int(pair["gt"]), seq, group)
            case["pairs"].append(parts)

        for source in SOURCES:
            entry = detection[seq, source]
            n, total, tp, fp = _ints(entry, "frames", "gt", "tp", "fp")
            item = case[source] = {"fp": fp, "ap": float(entry["AP50"]), "hits": []}
            for group, parts in zip(GROUPS, case["pairs"], strict=True):
                gt, hits = _ints(det[seq, source, *group], "gt", "tp")
                _validate(gt == sum(parts) and 0 <= hits <= gt, seq, source, group)
                if source != "permatrack":
                    _validate(hits == parts[0] + parts[1 if source == "tiled" else 2],
                              seq, source, "paired", group)
                item["hits"].append(hits)
            _validate((n, total, tp) == (frames, sum(case["pairs"][0]), item["hits"][0]),
                      seq, source, "detection")

            for method in METHODS:
                overall = summary[source][seq, method]
                cells = []
                for group, parts in zip(GROUPS, case["pairs"], strict=True):
                    row = trk[seq, source, method, *group]
                    gt, matched, ids = _ints(row, "gt", "matched", "idsw")
                    _validate(gt == sum(parts) and 0 <= ids <= matched <= gt,
                              seq, source, method, group)
                    cells.append([matched, ids])
                matched, ids = cells[0]
                _validate(_ints(overall, "frames", "CLR_TP", "CLR_FN", "IDSW")
                          == [frames, matched, total - matched, ids], seq, source, method)
                item[method] = {"hota": float(overall["HOTA"]), "idf": float(overall["IDF1"]),
                                "cells": cells}
    return records


def build(results: Path, destination: Path):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    raw = json.dumps(payload(results), separators=(",", ":"), allow_nan=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(template.replace("__DATA__", raw.replace("<", r"\u003c")),
                           encoding="utf-8")
    print(f"Offline explorer: {destination}")


if __name__ == "__main__":
    build(OUTPUT / "results", OUTPUT / "figures" / "validation.html")
