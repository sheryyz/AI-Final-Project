"""Tiled YOLOX-S on training_minus_val only. No downloads.

    python -m vehicle.dev_detection --backend GPU --reuse --wait-seconds 1800
    python -m vehicle.dev_detection --verify
"""
import argparse
from hashlib import sha256
import json
import time

import cv2
import numpy as np

from . import detector
from .full_detection import DIRECTORY, IntelDetector, CpuDetector, save_archive
from .kitti import DATA, lengths, load_detections

SPLIT = "training_minus_val"
META = DIRECTORY / "dev"


class IntelTiles(IntelDetector):
    """Reuse validation's FP32 queue and decoding, omitting the full-width view."""

    def batch(self, frames):
        self.parts.clear()
        for i, frame in enumerate(frames):
            tile = detector.tile_width(frame.shape[1])
            for j, view in enumerate((frame[:, :tile], frame[:, -tile:])):
                blob, ratio = detector.prepare_view(view)
                self.queue.start_async([blob], ((i, j), ratio, view.shape), share_inputs=False)
        self.queue.wait_all()
        for i, frame in enumerate(frames):
            yield detector.merge_tiles(self.parts[i, 0], self.parts[i, 1], frame.shape[1])


class CpuTiles(CpuDetector):
    def batch(self, frames):
        for frame in frames:
            yield detector.tile_pair(self.net, frame)


def paths_for(seq):
    return DIRECTORY / "tiled" / f"{seq}.npz", META / f"{seq}.json"


def verify(seq, count):
    """Offline SHA-256 and box checks. Requires neither source PNGs nor the network."""
    path, meta = paths_for(seq)
    info = json.loads(meta.read_text(encoding="utf-8"))
    expected = dict(sequence=seq, split=SPLIT, frames=count, model=detector._SHA256,
                    tiled=sha256(path.read_bytes()).hexdigest())
    if not expected.items() <= info.items():
        raise ValueError(f"Invalid development metadata or archive checksum for {seq}")
    width, height = info["width"], info["height"]
    if info["backend"] not in ("GPU", "CPU") or not info["version"] or min(width, height) <= 0:
        raise ValueError(f"Invalid inference settings for {seq}")
    values = load_detections("tiled", seq, count, full=True)
    for i, boxes in enumerate(values):
        if not (boxes.dtype == np.float32 and boxes.ndim == 2 and boxes.shape[1] == 5
                and np.isfinite(boxes).all() and (boxes[:, :2] >= 0).all()
                and (boxes[:, :2] < boxes[:, 2:4]).all()
                and (boxes[:, 2:4] <= (width - 1, height - 1)).all()
                and ((.1 <= boxes[:, 4]) & (boxes[:, 4] <= 1)).all()):
            raise ValueError(f"Invalid detection at {seq}/{i}")
    if sum(map(len, values)) != info["boxes"]:
        raise ValueError(f"Wrong box count for {seq}")
    print(f"{seq} verified {count} frames, {info['boxes']} boxes", flush=True)
    return info["backend"], info["version"]


def predict(engine, backend, seq, paths):
    start = time.perf_counter()
    values = {}
    size = None
    for first in range(0, len(paths), 24):
        frames = [detector.read_image(p) for p in paths[first:first + 24]]
        size = size or frames[0].shape[:2]
        if any(frame.shape[:2] != size for frame in frames):
            raise ValueError(f"Frame dimensions changed in {seq}")
        for offset, boxes in zip(range(len(frames)), engine.batch(frames), strict=True):
            values[str(first + offset)] = boxes
        print(f"{seq} {len(values)}/{len(paths)} tiled frames  {time.perf_counter()-start:.1f}s",
              flush=True)
    path, meta = paths_for(seq)
    save_archive(path, values)
    info = dict(sequence=seq, split=SPLIT, frames=len(paths), model=detector._SHA256,
                backend=backend, version=engine.version, opencv=cv2.__version__,
                numpy=np.__version__, tiled=sha256(path.read_bytes()).hexdigest(),
                width=size[1], height=size[0], boxes=sum(map(len, values.values())))
    META.mkdir(exist_ok=True, parents=True)
    temp = meta.with_suffix(".tmp.json")
    temp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    temp.replace(meta)
    verify(seq, len(paths))


def ready(remaining, wait):
    deadline = time.monotonic() + wait
    print(f"Waiting for one complete sequence from {list(remaining)}", flush=True)
    while True:
        for seq, count in remaining.items():
            folder = DATA / "images" / seq
            if folder.is_dir() and len(list(folder.glob("*.png"))) == count:
                paths = detector.image_paths(folder)
                if [p.name for p in paths] != [f"{i:06d}.png" for i in range(count)]:
                    raise ValueError(f"Invalid image index for {seq}")
                return seq, paths
        if time.monotonic() >= deadline:
            raise FileNotFoundError(f"Missing complete images for {list(remaining)}")
        time.sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("GPU", "CPU"), default="GPU")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--verify", "--verify-only", action="store_true",
                        help="Check all cached development sequences offline, no inference")
    parser.add_argument("--wait-seconds", type=int, default=0,
                        help="Maximum wait for the next complete sequence")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    remaining = lengths(SPLIT)
    if (len(remaining), sum(remaining.values())) != (12, 5027) or remaining.keys() & lengths().keys():
        raise ValueError("Expected the disjoint 12-sequence KITTI development split")
    formats = set()
    for seq, count in list(remaining.items()):
        if args.verify or (args.reuse and all(p.is_file() for p in paths_for(seq))):
            formats.add(verify(seq, count))
            del remaining[seq]
    if len(formats) > 1:
        parser.error("Mixed backends or versions in development cache.")
    if remaining:
        if sha256(detector.MODEL.read_bytes()).hexdigest() != detector._SHA256:
            raise ValueError(f"Wrong YOLOX-S checksum: {detector.MODEL}")
        engine = (IntelTiles if args.backend == "GPU" else CpuTiles)(detector.MODEL)
        if formats and (args.backend, engine.version) not in formats:
            parser.error("Partial cache uses a different engine. Regenerate without --reuse.")
        while remaining:
            seq, paths = ready(remaining, args.wait_seconds)
            predict(engine, args.backend, seq, paths)
            del remaining[seq]
    print(f"{SPLIT}: all 12 tiled detection archives verified (5027 frames).")


if __name__ == "__main__":
    main()
