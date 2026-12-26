"""Cross-check bundled tables. Use --videos to decode the four local demos."""
import argparse
from collections import Counter
from csv import DictReader
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs/results"
VAL = {"0002": 233, "0006": 270, "0007": 800, "0008": 390, "0010": 294,
       "0013": 340, "0014": 106, "0016": 209, "0018": 339}
METHODS = {"iou", "baseline", "gate", "adaptive", "both"}


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(DictReader(stream))


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def tracking(tag, lengths):
    folder = RESULTS / tag
    total = read(folder / "summary.csv")
    rows = read(folder / "sequences.csv")
    events = read(folder / "switches.csv")
    counts = Counter((r["method"], r["sequence"]) for r in events)
    check(len(total) == len(METHODS) and {r["method"] for r in total} == METHODS, tag)
    check(len(rows) == len(lengths) * len(METHODS), tag)
    check(len(events) == sum(int(r["IDSW"]) for r in total), tag)
    for row in total:
        name = row["method"]
        group = [r for r in rows if r["method"] == name]
        desc = f"{tag}/{name}"
        check({r["sequence"]: int(r["frames"]) for r in group} == lengths, desc)
        for key in ("IDSW", "Frag", "frames", "CLR_TP", "CLR_FP", "CLR_FN"):
            check(sum(int(r[key]) for r in group) == int(row[key]), f"{desc}/{key}")
        for r in group:
            check(counts[name, r["sequence"]] == int(r["IDSW"]), desc)
        for key in ("HOTA", "IDF1", "AssA", "DetA"):
            check(0 <= float(row[key]) <= 100, f"{desc}/{key}")
    print(f"{tag}: {len(total)} methods, {sum(lengths.values())} frames, switch counts verified")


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
    args = parser.parse_args()
    tracking("permatrack_val", VAL)
    for seq in ("0002", "0014"):
        table = read(RESULTS / f"detection_{seq}/summary.csv")
        check(len(table) == 3 and {r["source"] for r in table} == {"permatrack", "yolox", "tiled"}, seq)
        for row in table:
            tp, fp, fn, gt = [int(row[k]) for k in ("tp", "fp", "fn", "gt")]
            check(int(row["frames"]) == VAL[seq] and row["sequence"] == seq and tp + fn == gt, seq)
            check(abs(float(row["precision"]) - 100 * tp / max(1, tp + fp)) < 0.0001, seq)
            check(abs(float(row["recall"]) - 100 * tp / gt) < 0.0001, seq)
        for source in ("yolox", "tiled"):
            tracking(f"{source}_val_{seq}", {seq: VAL[seq]})
        if args.videos:
            for suffix in ("", "_tiled"):
                video(seq + suffix, VAL[seq])


if __name__ == "__main__":
    main()
