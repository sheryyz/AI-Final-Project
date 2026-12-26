"""Overlay KITTI car identities and observed paths. No future frames are predicted."""
from __future__ import annotations

import argparse
import os
import uuid
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from .detector import ROOT, image_paths, read_image


# OpenCV colors are BGR.
_DARK = (32, 24, 14)
_LIGHT = (250, 249, 243)
_ACCENT = (185, 236, 65)
_PALETTE = (_ACCENT, (72, 194, 255), (249, 163, 132), (129, 144, 255),
            (48, 245, 175), (255, 210, 49), (232, 143, 242), (83, 234, 250))
_AA = cv2.LINE_AA
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def read_tracks(path: Path):
    """KITTI tracking format, frame index starts at zero; score is optional."""
    tracks = defaultdict(list)
    with path.open(encoding="utf-8-sig") as handle:
        for idx, line in enumerate(handle, 1):
            row = line.split()
            if not row:
                continue
            if len(row) not in {17, 18}:
                raise ValueError(f"{path}:{idx} expected KITTI tracking format")
            if row[2].lower() != "car":
                continue
            frame, identity = map(int, row[:2])
            box = tuple(round(float(v)) for v in row[6:10])
            tracks[frame].append((identity, box))
    return tracks


def _draw_cars(frame, cars, number, history):
    """Use bottom-center of each box as the point on the road."""
    h, w = frame.shape[:2]
    labels = []
    maturity = 0
    for identity, (x1, y1, x2, y2) in cars:
        x1, x2 = max(x1, 0), min(x2, w - 1)
        y1, y2 = max(y1, 0), min(y2, h - 1)
        if x1 >= x2 or y1 >= y2:
            continue
        color = _PALETTE[identity % len(_PALETTE)]
        trail = history[identity]
        if trail and number - trail[-1][0] > 1:
            trail.clear()  # never invent motion across detection gaps
        point = ((x1 + x2) // 2, y2)
        trail.append((number, point))
        if len(trail) > 1:
            poly = np.array([p for _, p in trail], dtype=np.int32)
            cv2.polylines(frame, [poly], False, _DARK, 4, _AA)
            cv2.polylines(frame, [poly], False, color, 2, _AA)
        cv2.rectangle(frame, (x1, y1), (x2, y2), _DARK, 3, _AA)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, _AA)
        cv2.circle(frame, point, 3, color, -1, _AA)
        text = f"ID {identity}"
        width = cv2.getTextSize(text, _FONT, .46, 1)[0][0] + 12
        x = max(0, min(x1, w - width))
        y = max(0, y1 - 23)
        for _ in range(4):
            if not any(x < u + span and u < x + width and abs(y - v) < 23
                       for u, v, span, *_ in labels):
                break
            y = max(0, y - 24)
        labels.append((x, y, width, color, text, y1))
        maturity += min(len(trail), 15) * min(x2 - x1, 120)
    for x, y, width, color, text, top in labels:
        cv2.line(frame, (x, y + 20), (x, top), color, 1, _AA)
        cv2.rectangle(frame, (x, y), (x + width, y + 21), color, -1)
        cv2.putText(frame, text, (x + 6, y + 16), _FONT, .46, _DARK, 1, _AA)
    return maturity


def _panel(image, seq, number, count, label, progress):
    h, w = image.shape[:2]
    panel = cv2.copyMakeBorder(image, 56, 36 + h % 2, 0, w % 2, cv2.BORDER_CONSTANT, value=_DARK)
    cv2.rectangle(panel, (20, 16), (24, 39), _ACCENT, -1)
    cv2.putText(panel, f"KITTI  /  {seq}", (39, 36), _FONT, .68, _LIGHT, 2, _AA)
    cv2.putText(panel, label, (235, 35), _FONT, .59, _ACCENT, 1, _AA)
    status = f"{count:02d} CARS     FRAME {number:04d}"
    sw = cv2.getTextSize(status, _FONT, .53, 1)[0][0]
    cv2.putText(panel, status, (w - sw - 22, 34), _FONT, .53, _LIGHT, 1, _AA)
    cv2.putText(panel, "CAR ID    /    OBSERVED PATH, LAST 20 FRAMES",
                (20, h + 80), _FONT, .43, _LIGHT, 1, _AA)
    cv2.line(panel, (410, h + 75), (w - 24, h + 75), (83, 72, 55), 2, _AA)
    cv2.line(panel, (410, h + 75), (410 + round((w - 434) * progress), h + 75), _ACCENT, 2, _AA)
    return panel


def render(images: Path, tracks: Path, output: Path, label: str, fps: float = 10.0):
    paths = image_paths(images)
    if any(int(b.stem) != int(a.stem) + 1 for a, b in zip(paths, paths[1:])):
        raise ValueError("Expected a consecutive frame range to render at the original frame rate")
    annotations = read_tracks(tracks)
    history = defaultdict(lambda: deque(maxlen=20))
    best_score, best, writer = -1, None, None
    output.parent.mkdir(parents=True, exist_ok=True)
    # OpenCV's Windows FFmpeg backend can fail on wide paths. Use a short
    # ASCII relative filename in the working directory before renaming.
    temp_dir = ROOT / ".cache" / "detector"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temporary = temp_dir / f"render-{uuid.uuid4().hex}.mp4"
    if temporary.drive == Path.cwd().drive:
        temporary = Path(os.path.relpath(temporary))
    try:
        for index, path in enumerate(paths):
            frame, number = read_image(path), int(path.stem)
            cars = annotations.get(number, [])
            score = _draw_cars(frame, cars, number, history)
            canvas = _panel(frame, images.name, number, len(cars), label, (index + 1) / len(paths))
            if writer is None:
                size = canvas.shape[1], canvas.shape[0]
                writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                if not writer.isOpened():
                    raise RuntimeError("OpenCV could not open MP4 writer (mp4v)")
            if (canvas.shape[1], canvas.shape[0]) != size:
                raise ValueError(f"Inconsistent frame size: {path}")
            writer.write(canvas)
            if score > best_score:
                best_score, best = score, canvas
        writer.release()
        if best_score <= 0:
            raise ValueError("No drawable cars: check frame numbers and KITTI class names")
        ok, jpg = cv2.imencode(".jpg", best, [cv2.IMWRITE_JPEG_QUALITY, 96])
        if not ok:
            raise RuntimeError("OpenCV failed to encode the keyframe")
        temporary.replace(output)
        output.with_suffix(".jpg").write_bytes(jpg.tobytes())
        print(f"Rendered {len(paths)} frames to {output}, preview {output.with_suffix('.jpg')}")
    finally:
        if writer is not None:
            writer.release()
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", required=True)
    parser.add_argument("--images", type=Path, default=ROOT / "data" / "images")
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="YOLOX-S + C-TWiX")
    parser.add_argument("--fps", type=float, default=10.0)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".mp4" or args.fps <= 0:
        parser.error("--output must be an .mp4 file and --fps must be positive")
    render(args.images / args.seq, args.tracks, args.output, args.label, args.fps)


if __name__ == "__main__":
    main()
