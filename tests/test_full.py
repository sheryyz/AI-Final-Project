"""Validation pipeline invariants that do not require the GPU runtime or KITTI."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from vehicle import full_detection as full
from vehicle.kitti import ROOT, load_detections
from vehicle.strata import GROUPS, groups
from vehicle.strata_detection import paired_rows


class FullValidation(unittest.TestCase):
    def test_groups_and_height_boundaries(self):
        self.assertEqual(len(set(GROUPS)), 16)
        for h, name in ((39.99, "small"), (40, "medium"), (79.99, "medium"), (80, "large")):
            self.assertEqual(set(groups(1, h)),
                             {("ALL", "ALL"), ("1", "ALL"), ("ALL", name), ("1", name)})
        for occ, h in ((3, 50), (0, 0), (1, float("nan"))):
            with self.assertRaises(ValueError):
                groups(occ, h)

    def test_paired_hits_are_aligned_per_gt(self):
        data = {"0002": (None, [[(0, 40), (0, 40), (1, 80), (2, 38)]])}
        scores = {("yolox", "0002"): [[.1, .7, .5, .49]],
                  ("tiled", "0002"): [[.5, .1, .9, .2]]}
        rows = list(paired_rows(["0002"], data, scores))
        self.assertEqual(len(rows), 32)
        total = rows[16]
        self.assertEqual([total[k] for k in ("gt", "both", "recovered", "lost", "neither", "net")],
                         [4, 1, 1, 1, 1, 0])
        medium = next(r for r in rows if r["height"] == "medium" and r["occlusion"] == "0")
        self.assertEqual((medium["lost"], medium["recovered"]), (1, 1))

    def test_projection_of_whole_and_tile_inputs(self):
        image = np.zeros((360, 1000, 3), np.uint8)
        views = list(full.view_inputs(image))
        self.assertEqual([shape[1] for _, (_, shape) in views], [1000, 580, 580])
        self.assertTrue(all(x.shape == (1, 3, 640, 640) for x, _ in views))
        self.assertTrue(np.all(views[0][0][0, :, 639, :] == 114))

    def test_cache_separation_and_corruption(self):
        with TemporaryDirectory(dir=ROOT / ".cache") as tmp:
            folder = Path(tmp) / "detections/full"
            frame = np.empty((0, 5), np.float32)
            car = np.array([[3, 4, 8, 40, .7]], np.float32)
            engine = type("Fake", (), {"version": "1", "batch": lambda self, x: [(frame, car)]})()
            with patch("vehicle.kitti.DATA", Path(tmp)), patch.object(full, "DIRECTORY", folder), \
                    patch.object(full.detector, "read_image", return_value=None):
                full.predict(engine, "CPU", "0002", ["stub"])
                self.assertEqual(full.cached("0002", 1), ("CPU", "1"))
                self.assertEqual(load_detections("yolox", "0002", 1, full=True)[0].shape, (0, 5))
                np.testing.assert_array_equal(load_detections("tiled", "0002", 1, full=True)[0], car)
                with self.assertRaises(FileNotFoundError):
                    load_detections("yolox", "0002", 1)
                (folder / "0002.npz").write_bytes(b"broken")
                with self.assertRaisesRegex(ValueError, "Broken"):
                    full.cached("0002", 1)
