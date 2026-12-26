"""Verify the defense videos locally. Run after rendering, without re-encoding."""
import argparse
from pathlib import Path
import re
import struct
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np


DEMO = Path(__file__).resolve().parents[1] / "outputs" / "demo"
FPS = 30
# (exclusive end in seconds, scene type). The final slide may be static.
VIDEOS = {
    "defense_comparison.mp4": ((5, "intro"), (15, "case"), (23, "case"),
                               (35, "case"), (43, "summary")),
    "0008_comparison.mp4": ((39, "stacked"),),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def faststart(path):
    """Check MP4 box order without matching byte strings inside the media payload."""
    size = path.stat().st_size
    found = set()
    with path.open("rb") as f:
        while f.tell() < size:
            start = f.tell()
            check(size - start >= 8, "truncated MP4 box")
            length, kind = struct.unpack(">I4s", f.read(8))
            if length == 1:
                check(size - start >= 16, "truncated extended size")
                length = struct.unpack(">Q", f.read(8))[0]
            elif length == 0:
                length = size - start
            check(f.tell() <= start + length <= size, f"invalid {kind!r} size")
            if kind == b"mdat":
                check(b"moov" in found, "faststart missing: mdat precedes moov")
            found.add(kind)
            f.seek(start + length)
    check({b"ftyp", b"moov", b"mdat"} <= found, "missing MP4 boxes")


def metadata(path, seconds):
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostats", "-nostdin",
           "-xerror", "-i", str(path), "-map", "0:v:0", "-c:v", "copy", "-f", "null", "-"]
    result = subprocess.run(cmd, capture_output=True)
    log = result.stderr.decode("utf-8", errors="replace")
    check(result.returncode == 0, log[-1200:])
    info = log.partition("Stream mapping:")[0]
    streams = [line for line in info.splitlines() if line.strip().startswith("Stream #")]
    check(len(streams) == 1 and "Video: h264 " in streams[0], f"expected one H.264 stream: {streams}")
    stream = streams[0]
    check(re.search(r"\byuv420p\b", stream) and "1920x1080" in stream, stream)
    check(re.search(r"\b30(?:\.0+)? fps\b", stream), stream)
    check(f"Duration: 00:00:{seconds:02}.00," in info, f"unexpected duration, expected {seconds}s")
    faststart(path)


def decode(cap, start, end, scene):
    """Count changes in each road view, allowing 10 Hz repeats and short pauses."""
    # At 1/6 scale, avoid the titles, clocks and changing statistics. For the
    # left/right cases inspect the original field of view above the zoom crops.
    views = {
        "case": (np.s_[37:81, 8:157], np.s_[37:81, 163:312]),
        "stacked": (np.s_[18:88, 8:248], np.s_[94:164, 8:248]),
    }
    regions = () if scene == "summary" else views["case" if scene == "case" else "stacked"]
    ref, last_change = [None, None], [start * FPS, start * FPS]
    changes, longest = [0, 0], [0, 0]
    for i in range(start * FPS, end * FPS):
        ok, frame = cap.read()
        check(ok and frame.shape == (1080, 1920, 3), f"frame {i}: missing or wrong dimensions")
        timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)
        check(abs(timestamp - i * 1000 / FPS) < 1, f"frame {i}: unexpected PTS {timestamp:.2f} ms")
        thumb = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
        check(gray.std() >= 3, f"frame {i}: blank or nearly uniform")
        for view, rect in enumerate(regions):
            roi = gray[rect]
            check(roi.std() >= 3, f"frame {i}, view {view+1}: nearly blank")
            if ref[view] is None:
                ref[view] = roi
            elif np.count_nonzero(cv2.absdiff(roi, ref[view]) > 10) >= roi.size * .003:
                ref[view] = roi
                changes[view] += 1
                last_change[view] = i
            longest[view] = max(longest[view], i - last_change[view])
    desc = f"{start:02}-{end:02}s {scene}"
    if scene == "summary":
        print(f"  {desc}: nonblank, static permitted")
        return
    check(min(changes) >= end - start, f"{desc}: insufficient visual changes {changes}")
    check(max(longest) < FPS * 3, f"{desc}: suspected freeze lasting {max(longest)/FPS:.2f}s")
    print(f"  {desc}: {changes} visible updates, longest hold {max(longest)/FPS:.2f}s")


def verify(path, scenes):
    seconds = scenes[-1][0]
    print(path.name, flush=True)
    metadata(path, seconds)
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        check(cap.isOpened(), "OpenCV could not open video")
        check(abs(cap.get(cv2.CAP_PROP_FPS) - FPS) < .001, "unexpected OpenCV frame rate")
        start = 0
        for end, scene in scenes:
            decode(cap, start, end, scene)
            start = end
        check(not cap.read()[0], f"extra frames beyond {seconds * FPS}")
    finally:
        cap.release()
    print(f"  OK: {seconds * FPS} frames, {seconds}s, 1920x1080, H.264 yuv420p, "
          "30 fps, silent, faststart")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reconnect", action="store_true", help="Check both tracking case reels")
    if parser.parse_args().reconnect:
        verify(DEMO / "reconnect.mp4", ((10, "case"), (20, "case"), (26, "summary")))
        verify(DEMO / "reconnect_support.mp4", ((10, "case"), (20, "case"), (26, "summary")))
    else:
        for name, sections in VIDEOS.items():
            verify(DEMO / name, sections)
