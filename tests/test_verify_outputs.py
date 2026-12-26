"""Offline checks with synthetic KITTI-shaped tables, PNG bytes and NPZ caches."""
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

from scripts import verify_outputs as verify


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


class Verification(unittest.TestCase):
    def setUp(self):
        cache = verify.ROOT / ".cache/tmp"
        cache.mkdir(exist_ok=True, parents=True)
        tmp = TemporaryDirectory(dir=cache)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_png_crc_and_frame_list(self):
        png = cv2.imencode(".png", np.zeros((12, 25, 3), np.uint8))[1].tobytes()
        folder = self.root / "0002"
        folder.mkdir()
        path = folder / "000000.png"
        with ZipFile(io.BytesIO(), "w") as archive:
            archive.writestr("training/image_02/0002/000000.png", png)
            path.write_bytes(png)
            self.assertEqual(verify.images(archive, folder, 1), [(25, 12)])
            path.write_bytes(png[:-1] + bytes([png[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "CRC"):
                verify.images(archive, folder, 1)
            with self.assertRaisesRegex(ValueError, "frame list"):
                verify.images(archive, folder, 2)

    def test_npz_requires_exact_keys_and_valid_boxes(self):
        path = self.root / "cache.npz"
        sizes = [(20, 10), (20, 10)]
        empty = np.empty((0, 5), dtype=np.float32)
        np.savez(path, **{"0": empty, "1": [[0, 0, 19, 9, .1]]})
        verify.boxes(path, sizes)
        np.savez(path, **{"0": empty, "2": empty})
        with self.assertRaisesRegex(ValueError, "frame keys"):
            verify.boxes(path, sizes)
        for bad, reason in [
            ([0, 0, 1, 1], "shape"),
            ([0, 0, 1, 1, np.nan], "nonfinite"),
            ([0, 0, np.inf, 1, .9], "nonfinite"),
            ([0, 0, 1, 1, .09], "confidence"),
            ([0, 0, 1, 1, 1.01], "confidence"),
            ([0, 0, 20, 9, .8], "coordinates"),
            ([0, -1, 19, 9, .8], "coordinates"),
            ([3, 0, 3, 9, .8], "coordinates"),
        ]:
            with self.subTest(row=bad):
                np.savez(path, **{"0": empty, "1": np.array([bad], dtype=np.float32)})
                with self.assertRaisesRegex(ValueError, reason):
                    verify.boxes(path, sizes)

    def test_curve_integral_and_score_order(self):
        path = self.root / "pr.csv"
        rows = {("yolox", "0002"): dict(gt="2", precision="100", recall="50", AP50="75")}
        points = [dict(source="yolox", sequence="0002", score=.6, precision=1, recall=.5),
                  dict(source="yolox", sequence="0002", score=.3, precision=.5, recall=1)]
        write(path, points)
        verify.curves(path, rows)
        rows["yolox", "0002"]["AP50"] = "74.9"
        with self.assertRaisesRegex(ValueError, "AP50"):
            verify.curves(path, rows)
        write(path, points[::-1])
        with self.assertRaisesRegex(ValueError, "PR order"):
            verify.curves(path, rows)

    def test_detection_pools_counts_and_handles_empty_sequences(self):
        row = dict(source="tiled", sequence="0002", frames=2, score_floor=.1, threshold=.5,
                   gt=3, tp=2, fp=0, fn=1, precision=100, recall=66.6667, AP50=66.6667)
        empty = dict(row, sequence="0014", frames=1, gt=0, tp=0, fn=0,
                     precision="", recall="", AP50="")
        total = dict(row, sequence=verify.COMBINED, frames=3)
        write(self.root / "sequences.csv", [row, empty])
        write(self.root / "pr.csv", [
            dict(source="tiled", sequence=seq, score=.7, precision=1, recall=2/3)
            for seq in ("0002", verify.COMBINED)
        ])
        lengths = {"0002": 2, "0014": 1}
        with patch.object(verify, "SOURCES", ("tiled",)):
            write(self.root / "summary.csv", [total])
            verify.detection(self.root, lengths, full=True)
            write(self.root / "summary.csv", [dict(total, fp=2, precision=50)])
            with self.assertRaisesRegex(ValueError, "fp: sum"):
                verify.detection(self.root, lengths, full=True)

    def test_one_switch_after_gap(self):
        folder = self.root / "permatrack_val"
        row = dict(source="permatrack", method="iou", sequence="0002", split="val", frames=3,
                   CLR_TP=2, CLR_FP=0, CLR_FN=0, IDSW=1, Frag=0,
                   HOTA=80, AssA=70, DetA=90, IDF1=80, MOTA=50, LocA=85)
        event = dict(method="iou", sequence="0002", gt_id=3, frame=2, previous_frame=0,
                     previous_id=4, current_id=5, missing_frames=1)
        write(folder / "sequences.csv", [row])
        write(folder / "summary.csv", [dict(row, sequence=verify.COMBINED)])
        write(folder / "switches.csv", [event])
        with patch.multiple(verify, RESULTS=self.root, METHODS={"iou"}):
            _, gaps = verify.tracking(folder.name, {"0002": 3})
            self.assertEqual(gaps["iou", verify.COMBINED], 1)
            for change in (dict(missing_frames=0), dict(current_id=4), dict(frame=3)):
                write(folder / "switches.csv", [dict(event, **change)])
                with self.assertRaisesRegex(ValueError, "switch"):
                    verify.tracking(folder.name, {"0002": 3})

    def test_strata_require_complete_margins_and_correct_gap_counts(self):
        path = self.root / "tracking.csv"
        rows, refs, gaps = [], {}, {}
        for seq in ("0002", verify.COMBINED):
            key = ("tiled", "both", seq)
            refs[key] = dict(CLR_TP=3, CLR_FN=0, IDSW=1)
            gaps[key] = 1
            for occ, height in verify.CELLS:
                hit = int(occ in ("ALL", "1") and height in ("ALL", "small"))
                rows.append(dict(source="tiled", method="both", sequence=seq,
                                 occlusion=occ, height=height, gt=3*hit, matched=3*hit,
                                 missed=0, idsw=hit, rematched_after_gap=hit, idsw_after_gap=hit,
                                 recall=100 if hit else "", idsw_per_1000=333.3333 if hit else ""))
        with patch.object(verify, "VAL", {"0002": 3}):
            write(path, rows)
            verify.strata(path, refs, {}, gaps)
            with self.assertRaisesRegex(ValueError, "gap events"):
                verify.strata(path, refs, {}, dict.fromkeys(refs, 0))
            with self.assertRaisesRegex(ValueError, "inconsistent GT"):
                verify.strata(path, refs, {("0002", "ALL", "ALL"): 4}, gaps)
            write(path, rows + [rows[0]])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                verify.strata(path, refs, {}, gaps)
            write(path, rows[:-1])
            with self.assertRaisesRegex(ValueError, "missing"):
                verify.strata(path, refs, {}, gaps)
            write(path, [*rows[:-1], dict(rows[-1], recall=0)])
            with self.assertRaisesRegex(ValueError, "recall"):
                verify.strata(path, refs, {}, gaps)
            write(path, [*rows[:-1], dict(rows[-1], gt=1, missed=1, recall=0)])
            with self.assertRaisesRegex(ValueError, "sum"):
                verify.strata(path, refs, {}, gaps)


if __name__ == "__main__":
    unittest.main()
