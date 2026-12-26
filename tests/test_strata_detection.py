"""Small cases for pooled detection AP and GT-based recall strata."""
from collections import Counter
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from vehicle.detection_eval import annotations_with_attributes, match_boxes, summarize_matches
from vehicle.kitti import ROOT, OUTPUT
from vehicle.strata_detection import ALL, evaluate, group_counts, group_rows, main


class DetectionStrata(unittest.TestCase):
    def setUp(self):
        (ROOT / ".cache").mkdir(exist_ok=True)
        temp = TemporaryDirectory(dir=ROOT / ".cache")
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_gt_attributes_and_height_boundaries(self):
        labels = self.folder / "gt/label_02"
        labels.mkdir(parents=True)
        (labels / "0002.txt").write_text(
            "0 1 Car 0 0 0 0 10 100 49.9\n"
            "0 2 Van 0 1 0 0 10 100 50\n"
            "0 3 Car 0 1 0 0 10 100 50\n"
            "0 4 Car 1 0 0 0 10 100 90\n"
            "0 5 Car 0 2 0 0 10 100 90\n"
            "0 6 Car 0 3 0 0 10 100 50\n"
            "0 7 DontCare -1 -1 -1 0 10 100 90\n")
        with patch("vehicle.detection_eval.DATA", self.folder):
            gt, attributes = annotations_with_attributes("0002", 1)
        self.assertEqual(list(map(len, gt[0])), [3, 3, 1])
        total, tp = group_counts(attributes, [[.49, .50, -np.inf]])
        self.assertEqual(total[ALL], 3)
        for key in [("0", "small"), ("1", "medium"), ("2", "large")]:
            self.assertEqual(total[key], 1)
        self.assertEqual(tp, Counter([ALL, ("1", "ALL"), ("ALL", "medium"), ("1", "medium")]))
        rows = list(group_rows("test", "0002", total, tp))
        self.assertEqual(len(rows), 16)
        self.assertTrue(all(r["recall"] == "" for r in rows if r["gt"] == 0))

    def test_overlapping_gt_matched_once_before_grouping(self):
        empty = np.empty((0, 4))
        gt = [[np.array([[0, 0, 40, 35], [0, 0, 40, 50]]), empty, empty]]
        # The high-score prediction overlaps BOTH GT; the weaker hit counts
        # in AP but does not recover the smaller vehicle at score >= 0.50.
        pred = [np.array([[0, 0, 40, 35, .3], [0, 0, 40, 50, .9],
                          [70, 0, 100, 40, .8]])]
        points, matched = match_boxes(pred, gt)
        total, tp = group_counts([[(0, 35), (2, 50)]], matched)
        self.assertEqual((total[ALL], tp[ALL], tp["0", "small"], tp["2", "medium"]), (2, 1, 0, 1))
        metrics, _ = summarize_matches(points, total[ALL])
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (1, 1, 1))
        self.assertAlmostEqual(metrics["AP50"], 83.3333)

    def test_combined_pr_reorders_events_across_sequences(self):
        empty = np.empty((0, 4))
        gt = [[np.array([[0, 0, 50, 50]]), empty, empty]]
        def predictions(source, seq, n, *, full):
            self.assertTrue(full)
            if seq == "0002":
                return [np.array([[0, 0, 50, 50, .6]])]
            return [np.array([[70, 0, 110, 40, .9], [0, 0, 50, 50, .6]])]

        with patch("vehicle.strata_detection.annotations_with_attributes",
                   return_value=(gt, [[(0, 50)]])), \
                patch("vehicle.strata_detection.load_detections", side_effect=predictions):
            evaluate({"0002": 1, "0014": 1}, self.folder)

        def read(name):
            with (self.folder / name).open(newline="", encoding="utf-8") as handle:
                return list(csv.DictReader(handle))
        summary = read("detection_val/summary.csv")
        self.assertEqual(len(summary), 3)
        # Pooled AP is 2/3, not the per-sequence mean (1 + 1/2)/2.
        self.assertTrue(all(float(r["AP50"]) == 66.6667 for r in summary))
        self.assertEqual(len(read("detection_val/sequences.csv")), 6)
        self.assertEqual(len(read("strata/detection.csv")), 3 * 3 * 16)
        curve = [r for r in read("detection_val/pr.csv")
                 if r["source"] == "yolox" and r["sequence"] == "COMBINED_SEQ"]
        self.assertEqual([float(r["score"]) for r in curve], [.9, .6])
        self.assertEqual([float(r["recall"]) for r in curve], [0, 1])

    def test_debug_mode_separates_cpu_and_full_cache(self):
        seqs = {"0002": 233, "0006": 270, "0014": 106}
        with patch("vehicle.strata_detection.lengths", return_value=seqs), \
                patch("vehicle.strata_detection.evaluate") as run:
            with patch("sys.argv", ["strata_detection"]):
                main()
            run.assert_called_once_with(seqs, OUTPUT / "results", full=True)
            with patch("sys.argv", ["strata_detection", "--seq", "0002", "0014"]):
                main()
            run.assert_called_with({"0002": 233, "0014": 106},
                                   ROOT / ".cache/detection_0002-0014", full=False)


if __name__ == "__main__":
    unittest.main()
