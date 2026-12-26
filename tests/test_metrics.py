"""Protocol tests independent of external detections or images."""
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from vehicle.kitti import ROOT, load_detections
from vehicle.detection_eval import evaluate_boxes


class Metrics(unittest.TestCase):
    def setUp(self):
        self.gt = [[np.array([[0, 0, 50, 50]]), np.array([[100, 0, 150, 50]]),
                    np.array([[200, 0, 260, 80]])]]

    def test_duplicates_and_ignore_regions(self):
        pred = [np.array([[0, 0, 50, 50, .9], [0, 0, 50, 50, .8],
                          [100, 0, 150, 50, .99], [210, 5, 245, 50, .98]])]
        metrics, _ = evaluate_boxes(pred, self.gt)
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["AP50"]), (1, 1, 100))

    def test_top_score_false_positive_and_ties(self):
        for high in (.9, .8):
            pred = [np.array([[300, 0, 354, 50, high], [0, 0, 50, 50, .8]])]
            metrics, _ = evaluate_boxes(pred, self.gt)
            self.assertEqual(metrics["AP50"], 50)

    def test_empty(self):
        metrics, curve = evaluate_boxes([np.empty((0, 5))], self.gt)
        self.assertEqual((metrics["AP50"], metrics["fn"], curve), (0, 1, []))

    def test_frame_and_class_isolation(self):
        (ROOT / ".cache").mkdir(exist_ok=True)
        with TemporaryDirectory(dir=ROOT / ".cache") as temp:
            path = Path(temp)
            (path / "permatrack").mkdir()
            (path / "detections").mkdir()
            (path / "permatrack/0002.txt").write_text(
                "0 0 1 0.8 20 20 60 60\n1 0 3 0.75 0 5 30 45\n")
            np.savez(path / "detections/0002.npz", **{"1": np.empty((0, 5))})
            with patch("vehicle.kitti.DATA", path):
                frames = load_detections("permatrack", "0002", 3)
                self.assertEqual(list(map(len, frames)), [0, 1, 0])
                np.testing.assert_allclose(frames[1], [[0, 5, 30, 45, .75]])
                with self.assertRaisesRegex(ValueError, "all 3 frames"):
                    load_detections("yolox", "0002", 3)
