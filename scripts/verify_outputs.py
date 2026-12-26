"""Cross-check experiment tables, optionally verifying full data and demos offline."""
import argparse
from collections import Counter, defaultdict
from csv import DictReader
from hashlib import sha256
from itertools import product
from math import isfinite
import os
from pathlib import Path
import struct
from zipfile import ZipFile

if __package__:
    from . import fetch_images
else:
    import fetch_images

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs/results"
VAL = {"0002": 233, "0006": 270, "0007": 800, "0008": 390, "0010": 294,
       "0013": 340, "0014": 106, "0016": 209, "0018": 339}
METHODS = {"iou", "baseline", "gate", "adaptive", "both"}
SOURCES = ("permatrack", "yolox", "tiled")
COMBINED = "COMBINED_SEQ"
OCCLUSIONS = ("0", "1", "2")
HEIGHTS = ("small", "medium", "large")
CELLS = tuple(product(("ALL", *OCCLUSIONS), ("ALL", *HEIGHTS)))


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = DictReader(stream)
        check(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), path)
        rows = list(reader)
        check(all(None not in r and None not in r.values() for r in rows), f"{path}: broken row")
        return rows


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def indexed(path, fields, expected):
    """Require one row for every expected key, including strata with zero GT."""
    rows = {}
    for row in read(path):
        key = tuple(row[f] for f in fields)
        check(key not in rows, f"{path}: duplicate {key}")
        rows[key] = row
    diff = set(expected) ^ rows.keys()
    check(not diff, f"{path}: missing or unexpected keys {sorted(diff)[:3]}")
    return rows


def summed(row, parts, columns, desc):
    for key in columns:
        check(sum(int(r[key]) for r in parts) == int(row[key]), f"{desc}/{key}: sum")


def rate(row, field, num, denom, desc, scale=100):
    raw = row[field]
    if denom:
        ok = raw != "" and abs(float(raw) - scale * num / denom) <= .00005001
    else:
        ok = raw == ""
    check(ok, f"{desc}/{field}: {raw!r}, expected {scale} * {num}/{denom}")


def tracking(tag, lengths):
    folder = RESULTS / tag
    keys = ("method", "sequence")
    rows = indexed(folder / "sequences.csv", keys, product(METHODS, lengths))
    rows.update(indexed(folder / "summary.csv", keys, product(METHODS, [COMBINED])))
    events = read(folder / "switches.csv")
    counts, gaps, seen = Counter(), Counter(), set()
    for event in events:
        name, seq = event["method"], event["sequence"]
        prev, frame, gap = (int(event[k]) for k in ("previous_frame", "frame", "missing_frames"))
        key = (name, seq, int(event["gt_id"]), frame)
        check(name in METHODS and seq in lengths and key not in seen, f"{tag}: switch {key}")
        seen.add(key)
        check(0 <= prev < frame < lengths[seq] and gap == frame - prev - 1
              and int(event["previous_id"]) != int(event["current_id"]), f"{tag}: switch {key}")
        for s in (seq, COMBINED):
            counts[name, s] += 1
            gaps[name, s] += gap > 0
    columns = ("IDSW", "Frag", "frames", "CLR_TP", "CLR_FP", "CLR_FN")
    for (name, seq), row in rows.items():
        desc = f"{tag}/{name}/{seq}"
        check(row["source"] == tag.split("_")[0] and row["split"] == "val", desc)
        check(int(row["frames"]) == lengths.get(seq, sum(lengths.values())), desc)
        check(all(int(row[k]) >= 0 for k in columns), desc)
        check(counts[name, seq] == int(row["IDSW"]), f"{desc}: switches")
        for key in ("HOTA", "IDF1", "AssA", "DetA", "LocA"):
            check(0 <= float(row[key]) <= 100, f"{desc}/{key}")
        check(isfinite(float(row["MOTA"])) and float(row["MOTA"]) <= 100, f"{desc}/MOTA")
        if seq == COMBINED:
            summed(row, [rows[name, s] for s in lengths], columns, desc)
    print(f"{tag}: {len(METHODS)} methods, {sum(lengths.values())} frames, switches verified")
    return rows, gaps


def detection(folder, lengths, full=False):
    keys = ("source", "sequence")
    file = "sequences.csv" if full else "summary.csv"
    rows = indexed(folder / file, keys, product(SOURCES, lengths))
    if full:
        rows.update(indexed(folder / "summary.csv", keys, product(SOURCES, [COMBINED])))
    for (source, seq), row in rows.items():
        desc = f"{folder.name}/{source}/{seq}"
        tp, fp, fn, gt = (int(row[k]) for k in ("tp", "fp", "fn", "gt"))
        check(min(tp, fp, fn) >= 0 and tp + fn == gt, f"{desc}: counts")
        check(int(row["frames"]) == lengths.get(seq, sum(lengths.values())), desc)
        check(float(row["score_floor"]) == .1 and float(row["threshold"]) == .5, desc)
        if tp + fp or row["precision"]:
            rate(row, "precision", tp, max(1, tp + fp), desc)
        rate(row, "recall", tp, gt, desc)
        check((not gt and row["AP50"] == "") or 0 <= float(row["AP50"]) <= 100, desc)
        if seq == COMBINED:
            summed(row, [rows[source, s] for s in lengths], ("gt", "tp", "fp", "fn"), desc)
    if full:
        curves(folder / "pr.csv", rows)
    return rows


def curves(path, rows):
    """Reintegrate AP50 from the pooled score order, not an average of per-sequence AP."""
    points = defaultdict(list)
    for r in read(path):
        key = (r["source"], r["sequence"])
        score, p, recall = (float(r[k]) for k in ("score", "precision", "recall"))
        check(key in rows and .1 <= score <= 1 and 0 <= p <= 1 and 0 <= recall <= 1, key)
        curve = points[key]
        check(not curve or (curve[-1][0] > score and curve[-1][2] <= recall), f"{key}: PR order")
        curve.append((score, p, recall))
    for key, row in rows.items():
        if not int(row["gt"]):
            continue
        curve = points[key]
        envelope = ap = 0.
        for i in reversed(range(len(curve))):
            _, p, recall = curve[i]
            envelope = max(envelope, p)
            ap += envelope * (recall - (curve[i-1][2] if i else 0.))
        rate(row, "AP50", ap, 1, key)
        _, p, recall = next((point for point in reversed(curve) if point[0] >= .5), (0, 0, 0))
        rate(row, "recall", recall, 1, key)
        if row["precision"]:
            rate(row, "precision", p, 1, key)


def strata(path, refs, gt_counts, gaps=None):
    """Compare joint cells, both margins, combined sequences and unstratified totals."""
    tracks = gaps is not None
    keys = ("source", "method", "sequence") if tracks else ("source", "sequence")
    columns = (("gt", "matched", "missed", "idsw", "rematched_after_gap", "idsw_after_gap")
               if tracks else ("gt", "tp", "fn"))
    rows = indexed(path, (*keys, "occlusion", "height"),
                   (key + cell for key in refs for cell in CELLS))
    for key, ref in refs.items():
        for occ, height in CELLS:
            index = (*key, occ, height)
            row = rows[index]
            values = tuple(int(row[k]) for k in columns)
            gt, hit, miss = values[:3]
            check(min(values) >= 0 and hit + miss == gt, f"{index}: counts")
            same_gt = (key[-1], occ, height)
            check(gt_counts.setdefault(same_gt, gt) == gt, f"{index}: inconsistent GT")
            rate(row, "recall", hit, gt, index)
            if tracks:
                switches, rematched, after = values[3:]
                check(after <= min(rematched, switches) and switches + rematched - after <= hit,
                      f"{index}: impossible switch or rematch count")
                rate(row, "idsw_per_1000", switches, hit, index, 1000)
            if occ == height == "ALL":
                if tracks:
                    expected = tuple(int(ref[k]) for k in ("CLR_TP", "CLR_FN", "IDSW"))
                    check(values[1:4] == expected and after == gaps[key], f"{index}: CLEAR or gap events")
                else:
                    check(values == tuple(int(ref[k]) for k in columns), f"{index}: detections")
            if occ == "ALL":
                summed(row, [rows[(*key, o, height)] for o in OCCLUSIONS], columns, index)
            if height == "ALL":
                summed(row, [rows[(*key, occ, h)] for h in HEIGHTS], columns, index)
            if key[-1] == COMBINED:
                summed(row, [rows[(*key[:-1], s, occ, height)] for s in VAL], columns, index)
    print(f"{path.name}: {len(rows)} strata, rates, margins and totals verified")
    return rows


def paired(dets):
    path = RESULTS / "strata/paired.csv"
    rows = indexed(path, ("sequence", "occlusion", "height"),
                   ((seq, *cell) for seq in (*VAL, COMBINED) for cell in CELLS))
    cols = ("gt", "both", "recovered", "lost", "neither", "net")
    for key, row in rows.items():
        seq, occ, height = key
        gt, both, recovered, lost, neither, net = (int(row[c]) for c in cols)
        check(min(both, recovered, lost, neither) >= 0 and gt == both+recovered+lost+neither, key)
        check(net == recovered-lost, key)
        for source, hits in (("yolox", both+lost), ("tiled", both+recovered)):
            d = dets[(source, *key)]
            check((gt, hits) == (int(d["gt"]), int(d["tp"])), f"{source}/{key}: paired counts")
        if seq == COMBINED:
            summed(row, [rows[s, occ, height] for s in VAL], cols, key)
        if height == "ALL":
            summed(row, [rows[seq, occ, h] for h in HEIGHTS], cols, key)
        if occ == "ALL":
            summed(row, [rows[seq, o, height] for o in OCCLUSIONS], cols, key)
    print(f"paired.csv: all {len(rows)} pairs of stratum counts verified")


def full(permatrack):
    tracks, gaps, gt = {}, {}, {}
    for source in SOURCES:
        rows, events = permatrack if source == "permatrack" else tracking(source + "_val", VAL)
        for key, row in rows.items():
            tracks[(source, *key)] = row
            gaps[(source, *key)] = events[key]
    detections = detection(RESULTS / "detection_val", VAL, full=True)
    paired(strata(RESULTS / "strata/detection.csv", detections, gt))
    strata(RESULTS / "strata/tracking.csv", tracks, gt, gaps)


def images(archive, directory, count):
    expected = [f"{i:06d}.png" for i in range(count)]
    check(sorted(p.name for p in directory.glob("*.png")) == expected, f"{directory}: frame list")
    sizes = []
    for name in expected:
        path = directory / name
        entry = archive.getinfo(f"training/image_02/{directory.name}/{name}")
        data = path.read_bytes()
        check(fetch_images.valid(data, entry), f"{path}: PNG size or CRC")
        sizes.append(struct.unpack_from(">II", data, 16))
    return sizes


def boxes(path, sizes):
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        check(len(z.files) == len(sizes) and set(z.files) == {str(i) for i in range(len(sizes))},
              f"{path}: frame keys")
        for i, (width, height) in enumerate(sizes):
            b = z[str(i)]
            desc = f"{path} frame {i}"
            check(b.ndim == 2 and b.shape[1] == 5 and b.dtype.kind == "f", f"{desc}: shape or dtype")
            check(np.isfinite(b).all(), f"{desc}: nonfinite")
            check(((b[:, 4] >= .1) & (b[:, 4] <= 1)).all(), f"{desc}: confidence")
            check((b[:, :2] >= 0).all() and (b[:, :2] < b[:, 2:4]).all()
                  and (b[:, 2:4] <= (width - 1, height - 1)).all(), f"{desc}: coordinates")


def inputs():
    # Read only a verified, local ZIP directory. Never call the downloader here.
    path = ROOT / ".cache/images/directory.bin"
    tail = path.read_bytes()
    check(sha256(tail).hexdigest() == fetch_images.TAIL_SHA256, f"{path}: corrupt KITTI index")
    data = ROOT / "data"
    with ZipFile(fetch_images.Window(tail, fetch_images.SIZE - fetch_images.TAIL)) as archive:
        for seq, count in VAL.items():
            sizes = images(archive, data / "images" / seq, count)
            for directory in ("detections/full", "detections/full/tiled"):
                boxes(data / directory / f"{seq}.npz", sizes)
            print(f"{seq}: {count} PNG checksums and both detector caches verified")


def video(name, frames):
    import cv2

    path = f"outputs/demo/{name}.mp4"
    cap = cv2.VideoCapture(path)
    try:
        check(cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS) - 10) < 0.01, path)
        n = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            shape = {"0002": (468, 1242), "0014": (462, 1224)}[name[:4]]
            check(image.shape[:2] == shape, path)
            n += 1
        check(n == frames, f"{path} expected {frames} frames, decoded {n}")
        print(f"{path}: {n} frames, 10 FPS")
    finally:
        cap.release()


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", action="store_true", help="Requires a full demo run")
    parser.add_argument("--full", action="store_true", help="Verify all 9 sequences and strata")
    parser.add_argument("--inputs", action="store_true", help="Verify KITTI PNGs and both NPZ caches")
    args = parser.parse_args()
    permatrack = tracking("permatrack_val", VAL)
    for seq in ("0002", "0014"):
        detection(RESULTS / f"detection_{seq}", {seq: VAL[seq]})
        for source in ("yolox", "tiled"):
            tracking(f"{source}_val_{seq}", {seq: VAL[seq]})
        if args.videos:
            for suffix in ("", "_tiled"):
                video(seq + suffix, VAL[seq])
    if args.full:
        full(permatrack)
    if args.inputs:
        inputs()


if __name__ == "__main__":
    main()
