"""Fetch only selected training sequences from KITTI's public tracking archive.

No image re-encoding. Verify every local PNG against its ZIP directory entry.
For KITTI's non-commercial research/education terms see
https://www.cvlibs.net/datasets/kitti/ .
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from http.client import IncompleteRead
import io
from pathlib import Path
import re
import struct
import subprocess
import time
import urllib.request
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "images"
OUT = ROOT / "data" / "images"
URLS = (
    "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_image_2.zip",
    "https://avg-kitti.s3.eu-central-1.amazonaws.com/data_tracking_image_2.zip",
    "https://avg-kitti.s3.amazonaws.com/data_tracking_image_2.zip",
)
# The 2018-05-11 KITTI tracking archive. Explicit offsets avoid a 15.8 GB download.
SIZE = 15_813_146_295
TAIL = 2_200_000
TAIL_SHA256 = "6a05120e5fe940859ef38769c897e50b007136db7fdd7193b0795d7be02c101c"
VAL = "0002 0006 0007 0008 0010 0013 0014 0016 0018".split()


class Window(io.BytesIO):
    """Address a ZIP suffix with its absolute byte offsets."""
    def __init__(self, data, start):
        super().__init__(data)
        self.start = start

    def tell(self):
        return self.start + super().tell()

    def seek(self, offset, whence=0):
        if whence == 0:
            offset -= self.start
        return self.start + super().seek(offset, whence)


def request_range(url, start, stop, args):
    target = f"{start}-{stop - 1}"
    if args.curl:
        flags = ["--noproxy", "*"] if args.direct else []
        result = subprocess.run(
            ["curl", "-sSf", *flags, "--ssl-revoke-best-effort", "--connect-timeout", "10",
             "--max-time", "48", "--max-filesize", str(stop - start),
             "--range", target, url], capture_output=True, check=False,
        )
        # On timeout resume from the last byte received, then verify the full PNG.
        if result.returncode not in (0, 18, 28, 56) or not result.stdout:
            raise OSError(result.stderr.decode(errors="replace")[:150])
        return result.stdout
    req = urllib.request.Request(url, headers={"Range": "bytes=" + target})
    opener = (urllib.request.build_opener(urllib.request.ProxyHandler({})).open
              if args.direct else urllib.request.urlopen)
    with opener(req, timeout=40) as resp:
        if resp.status != 206 or resp.headers.get("Content-Range") != f"bytes {target}/{SIZE}":
            raise OSError("Unexpected KITTI byte range. Check the ZIP version or use --archive.")
        return resp.read(stop - start)


def fetch(start, stop, args):
    buf = bytearray()
    for attempt in range(12):
        url = URLS[(start + attempt) % len(URLS)]
        try:
            buf.extend(request_range(url, start + len(buf), stop, args))
            if len(buf) == stop - start:
                return buf
        except IncompleteRead as err:
            buf.extend(err.partial)
        except (OSError, EOFError) as err:
            if attempt == 11:
                raise
            if getattr(err, "code", None) in (401, 403):
                raise
            time.sleep(min(0.4 * (attempt + 1), 2))
    raise OSError(f"Incomplete range {start}-{stop}")


def open_zip(args):
    if args.archive:
        return zipfile.ZipFile(args.archive)
    cache_file = CACHE / "directory.bin"
    tail = cache_file.read_bytes() if cache_file.is_file() else b""
    if sha256(tail).hexdigest() != TAIL_SHA256:
        CACHE.mkdir(parents=True, exist_ok=True)
        starts = list(range(SIZE - TAIL, SIZE, 200_000))
        with ThreadPoolExecutor(args.jobs) as pool:
            chunks = pool.map(lambda i: fetch(i, i + 200_000, args), starts)
            tail = b"".join(chunks)
        if sha256(tail).hexdigest() != TAIL_SHA256:
            raise ValueError("KITTI ZIP index changed or incomplete. Try --archive.")
        cache_file.write_bytes(tail)
    return zipfile.ZipFile(Window(tail, SIZE - TAIL))


def valid(data, entry):
    return (len(data) == entry.file_size and data.startswith(b"\x89PNG\r\n\x1a\n")
            and zlib.crc32(data) == entry.CRC)


def get_frame(archive, entry, dest, args):
    if dest.is_file() and valid(dest.read_bytes(), entry):
        return 0
    if args.archive:
        png = archive.read(entry)
    else:
        if entry.compress_type != zipfile.ZIP_STORED:
            raise ValueError("Unexpected ZIP compression, use --archive.")
        start = entry.header_offset
        raw = fetch(start, start + entry.file_size + 256, args)
        name_len, extra_len = struct.unpack_from("<HH", raw, 26)
        if raw[:4] != b"PK\x03\x04" or raw[30:30 + name_len] != entry.filename.encode():
            raise ValueError(f"ZIP entry mismatch for {entry.filename}")
        offset = 30 + name_len + extra_len
        png = raw[offset:offset + entry.file_size]
    if not valid(png, entry):
        raise ValueError(f"PNG size or CRC mismatch for {entry.filename}")
    temp = dest.with_suffix(".png.part")
    temp.write_bytes(png)
    temp.replace(dest)
    return len(png)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences", nargs="+", default=["0002"],
                        help="Training sequence numbers (default 0002) or val for all nine.")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--archive", type=Path, help="Local data_tracking_image_2.zip instead of S3.")
    parser.add_argument("--curl", action="store_true", help="Use Windows curl.exe for range requests.")
    parser.add_argument("--direct", action="store_true", help="Open direct HTTPS connections to KITTI.")
    args = parser.parse_args()
    if not 1 <= args.jobs <= 32:
        parser.error("--jobs should be in [1, 32]")
    sequences = VAL if args.sequences == ["val"] else args.sequences
    start = time.monotonic()
    with open_zip(args) as archive, ThreadPoolExecutor(args.jobs) as pool:
        for seq in sequences:
            if not re.fullmatch(r"\d{1,4}", seq):
                parser.error("Expected a numeric sequence ID")
            seq = seq.zfill(4)
            entries = sorted(
                (e for e in archive.infolist() if re.fullmatch(
                    rf"training/image_02/{seq}/[0-9]{{6}}\.png", e.filename)),
                key=lambda e: e.filename,
            )
            if not entries or any(Path(e.filename).stem != f"{i:06d}" for i, e in enumerate(entries)):
                raise ValueError(f"Missing or non-contiguous KITTI training sequence {seq}")
            folder = OUT / seq
            folder.mkdir(parents=True, exist_ok=True)
            jobs = [pool.submit(get_frame, archive, e, folder / Path(e.filename).name, args)
                    for e in entries]
            total = 0
            errors = []
            for n, job in enumerate(as_completed(jobs), 1):
                try:
                    total += job.result()
                except Exception as err:
                    errors.append(str(err))
                    print(seq, "error:", err, flush=True)
                if n == 1 or n % 10 == 0 or n == len(entries):
                    print(f"{seq}: {n - len(errors)}/{len(entries)} verified, "
                          f"{total / 1e6:.1f} MB new, elapsed {time.monotonic() - start:.1f}s", flush=True)
            if errors:
                raise SystemExit(f"Failed to fetch {len(errors)} frames. Re-run the same command to resume.")


if __name__ == "__main__":
    main()
