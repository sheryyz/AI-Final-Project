"""Consistent frame numbering and box conventions across both detectors."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"


def lengths(split="val"):
    path = DATA / "gt" / f"evaluate_tracking.seqmap.{split}"
    if not path.is_file():
        raise FileNotFoundError("Run python scripts/fetch_tracking.py first.")
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    return {row[0]: int(row[3]) for row in rows}


def load_detections(source, seq, count, *, full=False):
    if source in ("yolox", "tiled"):
        directory = DATA / "detections"
        if full:
            directory = directory / "full"
        if source == "tiled":
            directory = directory / "tiled"
        with np.load(directory / f"{seq}.npz", allow_pickle=False) as z:
            if set(z.files) != {str(i) for i in range(count)}:
                raise ValueError(f"{seq}: need all {count} frames, including empty frames")
            return [z[str(i)] for i in range(count)]
    if source != "permatrack":
        raise ValueError(source)
    detections = [[] for _ in range(count)]
    for line in (DATA / "permatrack" / f"{seq}.txt").read_text().splitlines():
        frame, _, cls, score, *coords = line.split()
        if int(cls) == 3:  # TWiX IDs include background. Car is 3, not COCO index 2.
            detections[int(frame)].append([*map(float, coords), float(score)])
    return [np.asarray(d, dtype=np.float32).reshape(-1, 5) for d in detections]


def save_tracks(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="\n") as f:
        for t, tracks in enumerate(frames):
            for x1, y1, x2, y2, score, track in tracks:
                f.write(f"{t} {int(track)} Car 0 0 0 {x1:.4f} {y1:.4f} {x2:.4f} {y2:.4f} "
                        f"0 0 0 0 0 0 0 {score:.6f}\n")
