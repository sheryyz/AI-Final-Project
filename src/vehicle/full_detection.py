"""Generate paired full-validation detections from the same original image.

Use OpenCV on CPU or asynchronous OpenVINO on an Intel GPU. Each view has
the same input tensor, decoding and NMS regardless of runtime. Precomputed
detections from the original two-sequence CPU demo are kept separately.
"""
import argparse
from hashlib import sha256
import json
import time

import cv2
import numpy as np

from . import detector
from .kitti import DATA, lengths, load_detections

DIRECTORY = DATA / "detections/full"


def view_inputs(frame):
    width = frame.shape[1]
    tile = detector.tile_width(width)
    for view in (frame, frame[:, :tile], frame[:, -tile:]):
        blob, ratio = detector.prepare_view(view)
        yield blob, (ratio, view.shape)


class IntelDetector:
    def __init__(self, path):
        import openvino as ov

        core = ov.Core()
        model = core.read_model(path.read_bytes(), b"")
        config = {"INFERENCE_PRECISION_HINT": "f32", "PERFORMANCE_HINT": "THROUGHPUT"}
        net = core.compile_model(model, "GPU", config)
        self.queue = ov.AsyncInferQueue(net, 0)
        self.version = ov.__version__
        print(f"OpenVINO {self.version}, {core.get_property('GPU', 'FULL_DEVICE_NAME')}, FP32")
        self.queue.set_callback(self._completed)
        self.parts = {}

    def _completed(self, request, metadata):
        key, ratio, shape = metadata
        self.parts[key] = detector.decode(request.get_output_tensor().data, ratio, shape)

    def batch(self, frames):
        self.parts.clear()
        for i, frame in enumerate(frames):
            for j, (blob, metadata) in enumerate(view_inputs(frame)):
                self.queue.start_async([blob], ((i, j), *metadata), share_inputs=False)
        self.queue.wait_all()
        for i, frame in enumerate(frames):
            yield (self.parts[i, 0],
                   detector.merge_tiles(self.parts[i, 1], self.parts[i, 2], frame.shape[1]))


class CpuDetector:
    version = cv2.__version__

    def __init__(self, path):
        self.net = cv2.dnn.readNetFromONNX(np.frombuffer(path.read_bytes(), dtype=np.uint8))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def batch(self, frames):
        for frame in frames:
            yield detector.infer_view(self.net, frame), detector.tile_pair(self.net, frame)


def save_archive(path, values):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **values)
    temp.replace(path)


def paths_for(seq):
    return DIRECTORY / f"{seq}.npz", DIRECTORY / "tiled" / f"{seq}.npz"


def cached(seq, count):
    path = DIRECTORY / f"{seq}.json"
    if not path.is_file() or not all(p.is_file() for p in paths_for(seq)):
        return None
    info = json.loads(path.read_text(encoding="utf-8"))
    if info["model"] != detector._SHA256 or info["frames"] != count or info["sequence"] != seq:
        raise ValueError(f"Wrong model or split for {seq}. Run again without --reuse.")
    for source, p in zip(("yolox", "tiled"), paths_for(seq)):
        if sha256(p.read_bytes()).hexdigest() != info[source]:
            raise ValueError(f"Broken detection cache {p}")
        load_detections(source, seq, count, full=True)
    return info["backend"], info["version"]


def predict(engine, backend, seq, paths):
    start = time.perf_counter()
    whole, tiled = {}, {}
    for first in range(0, len(paths), 24):
        frames = [detector.read_image(p) for p in paths[first:first + 24]]
        for offset, (a, b) in enumerate(engine.batch(frames)):
            key = str(first + offset)
            whole[key], tiled[key] = a, b
        if len(whole) != first + len(frames):
            raise ValueError(f"Incomplete inference at {seq}/{first}")
        print(f"{seq}  {len(whole)}/{len(paths)} paired frames  {time.perf_counter()-start:.1f}s",
              flush=True)
    a, b = paths_for(seq)
    save_archive(a, whole)
    save_archive(b, tiled)
    info = dict(sequence=seq, frames=len(paths), model=detector._SHA256,
                backend=backend, version=engine.version, opencv=cv2.__version__,
                numpy=np.__version__, yolox=sha256(a.read_bytes()).hexdigest(),
                tiled=sha256(b.read_bytes()).hexdigest())
    path = DIRECTORY / f"{seq}.json"
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("GPU", "CPU"), default="CPU")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--wait-seconds", type=int, default=0, help="Per sequence, if fetching concurrently")
    args = parser.parse_args()
    cv2.setNumThreads(1 if args.backend == "GPU" else 4)
    remaining = lengths()
    formats = set()
    if args.reuse:
        for seq, count in list(remaining.items()):
            known = cached(seq, count)
            if known:
                formats.add(known)
                del remaining[seq]
                print(f"{seq} verified {count} cached frame pairs")
    if len(formats) > 1:
        parser.error("Different engines in validation cache. Regenerate without --reuse.")
    if not remaining:
        return
    path = detector.fetch_model()
    engine = (IntelDetector if args.backend == "GPU" else CpuDetector)(path)
    if formats and (args.backend, engine.version) not in formats:
        parser.error("Partial cache uses a different engine. Regenerate without --reuse.")
    while remaining:
        deadline = time.monotonic() + args.wait_seconds
        while True:
            for seq, count in remaining.items():
                folder = DATA / "images" / seq
                if folder.is_dir() and len(list(folder.glob("*.png"))) == count:
                    break
            else:
                if time.monotonic() >= deadline:
                    raise FileNotFoundError(f"Need complete sequences: {list(remaining)}")
                time.sleep(3)
                continue
            break
        paths = detector.image_paths(folder)
        if [int(p.stem) for p in paths] != list(range(count)):
            raise ValueError(f"Invalid image index for {seq}")
        predict(engine, args.backend, seq, paths)
        del remaining[seq]


if __name__ == "__main__":
    main()
