"""Check frame evidence without downloading KITTI images or models."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from vehicle.comparison import CLIPS, project
from vehicle.comparison_data import detection, track_target
from vehicle.kitti import ROOT, save_tracks


class VideoTimeline(unittest.TestCase):
    def test_cases_show_all_original_frames_once_before_holds(self):
        for clip, ticks in zip(CLIPS, (100, 80, 120), strict=True):
            timeline = list(clip.timeline())
            self.assertEqual(sum(t for _, t, _ in timeline), ticks)
            self.assertEqual([n for n, _, pause in timeline if not pause],
                             list(range(clip.start, clip.end+1)))
            for i, (n, _, pause) in enumerate(timeline):
                if pause:
                    self.assertGreater(i, 0)
                    self.assertEqual(timeline[i-1][0], n)
                    self.assertFalse(timeline[i-1][2])

    def test_source_crop_and_panel_have_the_same_coordinate_map(self):
        src, dst = (516, 150, 132, 53), (976, 505, 900, 362)
        self.assertEqual(project((516, 150, 648, 203), src, dst), (976, 505, 1876, 867))
        self.assertEqual(project((549, 150, 615, 203, .73), src, dst), (1201, 505, 1651, 867))


class ComparisonData(unittest.TestCase):
    def setUp(self):
        cache = ROOT / ".cache/video"
        cache.mkdir(parents=True, exist_ok=True)
        temp = TemporaryDirectory(dir=cache)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_detection_keeps_raw_ids_and_exact_boxes_on_ties(self):
        gt = self.folder / "gt"
        (gt / "label_02").mkdir(parents=True)
        (gt / "evaluate_tracking.seqmap.val").write_text("0001 empty 0 2\n")
        (gt / "label_02/0001.txt").write_text(
            "0 8 Car 0 2 0 0 0 40 40\n"
            "0 2 Van 0 0 0 80 0 120 40\n"
            "0 13 Car 0 0 0 10 0 50 40\n"
            "0 5 Car 1 0 0 130 0 170 40\n"
            "0 9 Car 0 3 0 200 0 240 40\n")
        full = self.folder / "detections/full"
        (full / "tiled").mkdir(parents=True)
        empty = np.empty((0, 5))
        # The first passing box overlaps both cars. At equal scores the two
        # distinct boxes must be assigned in input order, with no box reuse.
        np.savez(full / "0001.npz",
                 **{"0": np.array([[0, 0, 40, 40, .49], [9, 0, 49, 40, .5]]), "1": empty})
        np.savez(full / "tiled/0001.npz",
                 **{"0": np.array([[9, 0, 49, 40, .75], [10, 0, 50, 40, .75]]), "1": empty})
        with patch("vehicle.kitti.DATA", self.folder), patch("vehicle.comparison_data.DATA", self.folder):
            first, second = detection("0001")
        self.assertEqual(first["gt"], {8: (0, 0, 40, 40), 13: (10, 0, 50, 40)})
        self.assertEqual(first["yolox"], {8: None, 13: (9, 0, 49, 40, .5)})
        self.assertEqual(first["tiled"], {8: (10, 0, 50, 40, .75), 13: (9, 0, 49, 40, .75)})
        self.assertEqual(second, {"gt": {}, "yolox": {}, "tiled": {}})

    def test_clear_uses_context_before_clip_and_restores_original_ids(self):
        run = self.folder / "runs/tiled_val"
        (run / "gt/label_02").mkdir(parents=True)
        (run / "gt/evaluate_tracking.seqmap.subset").write_text("0001 empty 0 3\n")
        (run / "gt/label_02/0001.txt").write_text(
            "".join(f"{t} 42 Car 0 0 0 0 0 40 40\n" for t in range(3)))
        # At t=1 track 58 has perfect overlap, but CLEAR must retain 21
        # for the baseline because that method used it at t=0.
        for method, initial in (("baseline", 21), ("both", 58)):
            save_tracks(run / method / "data/0001.txt", [
                [[0, 0, 40, 40, .9, initial]],
                [[3, 0, 43, 40, .9, 21], [0, 0, 40, 40, .9, 58]], []])
        with patch("vehicle.comparison_data.OUTPUT", self.folder):
            frames = track_target("0001", 42, 1, 2)
            with self.assertRaises(ValueError):
                track_target("0001", 42, 1, 3)
        self.assertEqual(frames, {
            1: {"baseline": (3, 0, 43, 40, 21), "both": (0, 0, 40, 40, 58)},
            2: {"baseline": None, "both": None}})
        self.assertIs(type(frames[1]["baseline"][-1]), int)
