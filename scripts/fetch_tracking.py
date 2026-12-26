"""Get only the KITTI files needed to reproduce TWiX, without full images."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import IncompleteRead
from pathlib import Path
import io
import struct
import time
import urllib.request
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "downloads"
DATA = ROOT / "data"
# URL, start byte in parent object, size in bytes, SHA-256 of selected bytes.
# The TrackEval archive packs all KITTI GT files contiguously in its ZIP.
ASSETS = {
    "weights.zip": ("https://mehdimiah.com/static/twix/weights.zip", 0, 776012,
                    "843fad6fedc81ba2d6b455b032be43713da78e60ac70b4f85fbe8d11281854fc"),
    "results.zip": ("https://mehdimiah.com/static/twix/results.zip", 0, 14159980,
                    "255ac5f0df1130451e0d04ef879840d8bb7db07e600e31930e9015c586d2ce53"),
    "kitti.gt": ("https://omnomnom.vision.rwth-aachen.de/data/TrackEval/data.zip",
                 22416131, 2506853, "d56b36b21e28d84177860fad7c2c7f7015445c8aacf79cfa0d2cc385f99248b2"),
}


def download(key):
    url, start, size, checksum = ASSETS[key]
    dest = CACHE / key
    step = 1024 * 1024

    def part(offset):
        end = min(size, offset + step)
        region = f"bytes={start+offset}-{start+end-1}"
        for attempt in range(12):
            try:
                request = urllib.request.Request(url, headers={"Range": region})
                with urllib.request.urlopen(request, timeout=60) as resp:
                    if resp.status == 200:
                        return resp.read()[start+offset:start+end]
                    data = resp.read()
                    if len(data) != end-offset:
                        raise OSError("Incomplete range")
                    return data
            except (OSError, IncompleteRead):
                if attempt == 11:
                    raise
                time.sleep(min(attempt + 1, 4))

    if dest.exists() and sha256(dest.read_bytes()).hexdigest() == checksum:
        return dest.read_bytes()
    with ThreadPoolExecutor(3) as pool:
        payload = b"".join(pool.map(part, range(0, size, step)))
    if sha256(payload).hexdigest() != checksum:
        raise ValueError(f"{key}: upstream bytes changed. Verify source before updating SHA-256.")
    dest.write_bytes(payload)
    return payload


def gt_entries(data):
    """Read local ZIP records from the SHA-verified TrackEval byte range."""
    cursor = 0
    while cursor < len(data):
        sig, _, flags, method, _, _, crc, size, length, n, extra = struct.unpack_from(
            "<4s5H3I2H", data, cursor)
        if sig != b"PK\x03\x04" or flags or method not in (0, 8):
            raise ValueError("Unexpected TrackEval record")
        cursor += 30
        name = data[cursor:cursor+n].decode()
        cursor += n + extra
        raw = data[cursor:cursor+size]
        cursor += size
        if name.endswith("/"):
            continue
        content = zlib.decompress(raw, -15) if method == 8 else raw
        if len(content) != length or zlib.crc32(content) != crc:
            raise ValueError(name)
        yield Path("gt") / name.split("kitti_2d_box_train/")[-1], content


def entries(key):
    data = download(key)
    if key == "kitti.gt":
        yield from gt_entries(data)
        return
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            rel = Path(name)
            if name.endswith("/"):
                continue
            if key == "weights.zip" and "/KITTIMOT/" in name and rel.name in {"args.json", "best_weights.pth.tar"}:
                yield Path("weights") / rel, z.read(name)
            if "/Detection/Permatrack/" in name and name.startswith(("KITTIMOT-val/", "KITTIMOT-training_minus_val/")):
                yield Path("permatrack") / rel.name, z.read(name)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    for key in ASSETS:
        count = 0
        for rel, contents in entries(key):
            path = (DATA / rel).resolve()
            if not path.is_relative_to(DATA.resolve()):
                raise ValueError(rel)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)
            count += 1
        print(f"{key}: verified, extracted {count} KITTI files")


if __name__ == "__main__":
    main()
