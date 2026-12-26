"""Synthetic coordinates only. Tests do not require KITTI or a model download."""
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from vehicle.detector import ROOT, decode, image_paths, tile_pair
from vehicle.render import read_tracks


class DetectorTests(unittest.TestCase):
    @patch("vehicle.detector.infer_view")
    def test_tile_merge_and_edge_rejection(self, view):
        left = np.array([[450, 30, 510, 75, .82], [430, 60, 579, 96, .91]])
        right = np.array([[30, 30, 90, 75, .83], [0, 150, 60, 200, .79],
                          [250, 120, 300, 170, .75]])
        view.side_effect = [left, right]
        det = tile_pair(None, np.zeros((375, 1000, 3), np.uint8))
        np.testing.assert_allclose(det, [[450, 30, 510, 75, .83], [670, 120, 720, 170, .75]])

    def test_empty(self):
        pred = np.zeros((1, 8400, 85), np.float32)
        self.assertEqual(decode(pred, 1, (375, 1242)).shape, (0, 5))

    def test_car_score_and_suppression(self):
        pred = np.zeros((1, 8400, 85), np.float32)
        # Stride 8: three detections share a center (40, 24) and size (16, 8).
        for offset in range(3):
            row = pred[0, 3 * 80 + 5 + offset]
            row[:4] = (-offset, 0, np.log(2), 0)
            row[4], row[7] = .8, .9 - offset / 10
        # A separate high-confidence pedestrian is not a car.
        pred[0, 1000, [4, 5, 7]] = [1, .99, .8]
        result = decode(pred, .5, (375, 1242))
        np.testing.assert_allclose(result, [[64, 40, 96, 56, .72]], atol=1e-5)

    def test_padded_region_is_ignored(self):
        pred = np.zeros((1, 8400, 85), np.float32)
        pred[0, 80 * 50 + 1, [4, 7]] = [.9, .9]
        self.assertEqual(decode(pred, .5, (375, 1242)).shape, (0, 5))

    def test_original_numbering_and_kitti_tracks(self):
        cache = ROOT / ".cache" / "detector"
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            folder = Path(tmp)
            for name in ("000023.png", "000008.png"):
                (folder / name).touch()
            self.assertEqual([int(p.stem) for p in image_paths(folder)], [8, 23])
            tracks = folder / "pred.txt"
            tracks.write_text("8 5 Car -1 -1 -1 20 12 190 200 0 0 0 0 0 0 0 0.8\n")
            self.assertEqual(read_tracks(tracks)[8], [(5, (20, 12, 190, 200))])


if __name__ == "__main__":
    unittest.main()
