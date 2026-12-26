"""Car detections from the COCO YOLOX-S model, using OpenCV DNN on CPU.

Model, license and preprocessing reference (OpenCV Zoo, Apache 2.0):
https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
NAME = "object_detection_yolox_2022nov.onnx"
MODEL = ROOT / "data" / "detector" / NAME
_SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
_URLS = (
    f"https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_yolox/{NAME}",
    f"https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/object_detection_yolox/{NAME}",
    f"https://huggingface.co/opencv/object_detection_yolox/resolve/main/{NAME}",
)
_SIDE = 640
_CAR = 2  # zero-based index in the model's COCO logits


def fetch_model(path: Path = MODEL) -> Path:
    """Download an intact copy only, allowing interrupted downloads to resume."""
    path = Path(path)
    if path.is_file():
        if hashlib.sha256(path.read_bytes()).hexdigest() != _SHA256:
            raise ValueError(f"Wrong YOLOX-S checksum, move the file before retrying: {path}")
        return path
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_suffix(".part")
    total = 35_858_002
    if part.exists() and part.stat().st_size > total:
        part.unlink()
    failures = 0
    while not part.exists() or part.stat().st_size < total:
        start = part.stat().st_size if part.exists() else 0
        stop = min(start + 2**21, total) - 1
        url = _URLS[failures % len(_URLS)]
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{stop}"})
        try:
            with urllib.request.urlopen(request, timeout=30) as resp:
                if resp.status == 200:
                    start, stop = 0, total - 1
                elif resp.headers.get("Content-Range") != f"bytes {start}-{stop}/{total}":
                    raise OSError("Incorrect model byte range")
                chunk = resp.read(stop - start + 2)
                if len(chunk) != stop - start + 1:
                    raise OSError("Incorrect model download size")
            with part.open("ab" if start else "wb") as out:
                out.write(chunk)
            failures = 0
        except (OSError, http.client.HTTPException) as exc:
            failures += 1
            if failures >= 20:
                raise
            if failures % 4 == 0:
                print(f"Retrying YOLOX-S at byte {start}: {exc}", flush=True)
            time.sleep(min(failures, 3))
    if hashlib.sha256(part.read_bytes()).hexdigest() != _SHA256:
        part.unlink()
        raise ValueError("YOLOX-S download failed SHA-256 validation")
    return part.replace(path)


def image_paths(directory: Path) -> list[Path]:
    """Use original KITTI frame numbers, never compact a gap in the sequence."""
    paths = sorted((p for p in directory.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
                    and p.stem.isdigit()), key=lambda p: int(p.stem))
    if not paths:
        raise FileNotFoundError(f"No numbered frames in {directory}")
    if len({int(p.stem) for p in paths}) != len(paths):
        raise ValueError(f"Duplicate frame number in {directory}")
    return paths


def read_image(path: Path) -> np.ndarray:
    # Read bytes via pathlib for non-ASCII Windows paths.
    frame = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Unreadable image: {path}")
    return frame


def _anchors():
    levels = []
    for stride in (8, 16, 32):
        n = _SIDE // stride
        y, x = np.indices((n, n))
        levels.append(np.column_stack((x.ravel(), y.ravel(), np.full(n * n, stride))))
    return np.concatenate(levels).astype(np.float32)


_GRID = _anchors()


def decode(prediction: np.ndarray, ratio: float, shape: tuple[int, ...],
           min_score: float = 0.10, nms_iou: float = 0.45) -> np.ndarray:
    """Decode raw YOLOX offsets, keep cars and undo top-left letterboxing."""
    rows = prediction.reshape(len(_GRID), 85)
    scores = rows[:, 4] * rows[:, 5 + _CAR]
    keep = (scores >= min_score) & (np.argmax(rows[:, 5:], axis=1) == _CAR)
    if not keep.any():
        return np.empty((0, 5), dtype=np.float32)
    rows, grid, scores = rows[keep], _GRID[keep], scores[keep]
    stride = grid[:, 2:] / ratio
    centers = (rows[:, :2] + grid[:, :2]) * stride
    half = np.exp(rows[:, 2:4]) * stride / 2
    # NMSBoxes accepts x, y, width, height. Clip only afterwards.
    rects = np.column_stack((centers - half, half * 2))
    chosen = cv2.dnn.NMSBoxes(rects.tolist(), scores.tolist(), 0.0, nms_iou)
    boxes = np.column_stack((centers - half, centers + half, scores))
    boxes = boxes[np.asarray(chosen, dtype=int).ravel()]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, shape[1] - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, shape[0] - 1)
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return boxes[valid].astype(np.float32)


def prepare_view(frame):
    h, w = frame.shape[:2]
    ratio = _SIDE / max(h, w)
    padded = np.full((_SIDE, _SIDE, 3), 114, np.uint8)
    nh, nw = max(1, int(h * ratio)), max(1, int(w * ratio))
    padded[:nh, :nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return cv2.dnn.blobFromImage(padded, swapRB=True), ratio


def infer_view(net, frame):
    blob, ratio = prepare_view(frame)
    net.setInput(blob)
    return decode(net.forward(), ratio, frame.shape)


def tile_pair(net, frame):
    """Enlarge distant cars in wide images. Reject artificial crop-edge boxes."""
    width = frame.shape[1]
    tile = tile_width(width)
    left = infer_view(net, frame[:, :tile])
    right = infer_view(net, frame[:, -tile:])
    return merge_tiles(left, right, width)


def tile_width(width):
    return round(width * 0.58)


def merge_tiles(left, right, width):
    tile = tile_width(width)
    left = left[left[:, 2] < tile - 3]
    right = right[right[:, 0] > 2]
    right[:, (0, 2)] += width - tile
    boxes = np.concatenate((left, right))
    if not len(boxes):
        return boxes
    rects = boxes[:, :4].copy()
    rects[:, 2:] -= rects[:, :2]
    keep = cv2.dnn.NMSBoxes(rects.tolist(), boxes[:, 4].tolist(), 0.0, 0.45)
    return boxes[np.asarray(keep, dtype=int).ravel()]


def detect_sequence(paths, model_path=MODEL, *, tiled=False) -> list[np.ndarray]:
    """Return one N x 5 float32 array per frame: x1, y1, x2, y2, car score."""
    path = fetch_model(Path(model_path))
    net = cv2.dnn.readNetFromONNX(np.frombuffer(path.read_bytes(), dtype=np.uint8))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    infer = tile_pair if tiled else infer_view
    return [infer(net, read_image(p)) for p in paths]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", nargs="+", help="KITTI sequence IDs, e.g. 0002 0006")
    parser.add_argument("--images", type=Path, default=ROOT / "data" / "images")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "detections")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tiled", action="store_true")
    args = parser.parse_args()
    if args.tiled:
        args.out = args.out / "tiled"
    cv2.setNumThreads(args.threads)
    sequences = args.seq or sorted(p.name for p in args.images.iterdir()
                                   if p.is_dir() and p.name.isdigit())
    if not sequences:
        parser.error(f"No image sequences under {args.images}")
    args.out.mkdir(exist_ok=True, parents=True)
    fetch_model(args.model)
    for seq in sequences:
        paths = image_paths(args.images / seq)
        dest = args.out / f"{seq}.npz"
        print(f"Detecting {seq} ({len(paths)} frames)", flush=True)
        start = time.perf_counter()
        predictions = detect_sequence(paths, args.model, tiled=args.tiled)
        elapsed = time.perf_counter() - start
        values = {str(int(p.stem)): boxes for p, boxes in zip(paths, predictions)}
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **values)
        tmp.replace(dest)
        print(f"{dest}: {sum(map(len, predictions))} car boxes, "
              f"{elapsed:.1f}s, {len(paths) / elapsed:.2f} frames/s incl. loading", flush=True)


if __name__ == "__main__":
    main()
