"""Small deterministic tests. Only the last case needs downloaded weights."""

import json
from collections import deque
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from vehicle import tracker


WEIGHTS = Path(__file__).resolve().parents[1] / "data" / "weights"
EMPTY = np.empty((0, 5))
CAR = np.array([[100, 140, 175, 200, 0.9]])


class AssociationTests(unittest.TestCase):
    def test_weak_edges_cannot_block_allowed_pair(self):
        scores = np.array([[0.64, 0.39], [0.38, -0.40]])
        self.assertEqual(tracker._assign(scores, 0.4), [])
        self.assertEqual(tracker._assign(scores, 0.4, gate=True), [(0, 0)])

    def test_impossible_and_rectangular_assignments(self):
        for gate in (True, False):
            self.assertEqual(tracker._assign(np.full((4, 2), 0.4), 0.4, gate), [])
            scores = np.array([[0.9], [0.5], [0.2]])
            self.assertEqual(tracker._assign(scores, 0.4, gate), [(0, 0)])

    def test_adaptation_requires_a_gap_and_competition(self):
        scores = np.array([[-0.2, -0.2], [0.8, -0.9]])
        ages = np.array([0.8, 0.0])
        theta = tracker._thresholds(scores, ages, -0.6, 0.8, 0.25, 0.6)
        np.testing.assert_allclose(theta, [[0.0, 0.0], [-0.6, -0.6]])
        self.assertEqual(tracker._assign(scores, theta), [(1, 0)])
        isolated = tracker._thresholds(scores[:1, :1], ages[:1], -0.6, 0.8, 0.25, 0.6)
        np.testing.assert_allclose(isolated, -0.6)

    def test_empty_gaps_and_filtering_in_iou(self):
        raw = np.vstack((CAR, [0, 0, 4, 4, 0.7], [0, 0, 60, 60, 0.1]))
        out, stats = tracker.run([raw, CAR, EMPTY, CAR], None, "iou")
        self.assertEqual([x.shape for x in out], [(1, 6), (1, 6), (0, 6), (1, 6)])
        self.assertEqual([x[0, 5] for x in out if len(x)], [1, 1, 2])
        self.assertEqual(stats["tracks_created"], 2)
        self.assertEqual(stats["detections"], 3)
        json.dumps(stats)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            tracker.run([], None, "unknown")
        with self.assertRaises(ValueError):
            tracker.run([np.array([[1, 2, 3, 4, np.nan]])], None, "iou")
        with self.assertRaises(ValueError):
            tracker.run([np.array([[4, 2, 3, 4, 1]])], None, "iou")

    def test_history_is_newest_first_with_original_timestamps_and_nan_padding(self):
        from torch import zeros

        def inspect_inputs(past, times, current, current_time, fps):
            np.testing.assert_equal(times[:, 0, 0].numpy(), [4, 1, np.nan, np.nan])
            np.testing.assert_allclose(past[0, 0].numpy(), CAR[0, :4] + 3)
            np.testing.assert_allclose(past[1, 0].numpy(), CAR[0, :4])
            self.assertTrue(np.isnan(past[2:].numpy()).all())
            np.testing.assert_allclose(current[0, 0].numpy(), CAR[0, :4])
            self.assertEqual(current_time.item(), 6)
            self.assertEqual(fps.item(), 10)
            return zeros((1, 1))

        history = deque([(4, CAR[0, :4] + 3), (1, CAR[0, :4])])
        tracker._scores((inspect_inputs, 4), [tracker._Track(1, history)], CAR, 6, 10)

    @patch("vehicle.tracker._load_stage", return_value=(None, 4))
    @patch("vehicle.tracker._scores", side_effect=[np.array([[-0.9]]), np.array([[0.2]])])
    def test_second_pass_recovers_track_after_gap(self, scores, _load):
        out, stats = tracker.run([CAR, EMPTY, CAR], WEIGHTS)
        self.assertEqual(out[0][0, 5], out[2][0, 5])
        self.assertEqual(stats["stage2_matches"], 1)
        self.assertEqual(stats["gap_reconnections"], 1)
        self.assertEqual(scores.call_count, 2)

    @patch("vehicle.tracker._load_stage", return_value=(None, 4))
    def test_ambiguity_after_gap_for_all_variants(self, _load):
        candidates = np.vstack([CAR, CAR + [35, 0, 35, 0, 0]])
        frames = [CAR, *([EMPTY] * 8), candidates]
        for name in ("baseline", "gate", "adaptive", "both"):
            with self.subTest(variant=name):
                affinities = [np.array([[-0.8, -0.7]]), np.array([[-0.21, -0.2]])]
                with patch("vehicle.tracker._scores", side_effect=affinities):
                    out, stats = tracker.run(frames, WEIGHTS, name)
                adaptive = name in ("adaptive", "both")
                self.assertEqual(1 in out[-1][:, 5], not adaptive)
                self.assertEqual(stats["adaptive_changes"], int(adaptive))
                self.assertEqual(stats["tracks_created"], 3 if adaptive else 2)
                self.assertEqual(len(set(out[-1][:, 5])), 2)

    @patch("vehicle.tracker._load_stage", return_value=(None, 4))
    def test_expiration_and_birth_boundary(self, _load):
        borderline = CAR.copy()
        borderline[:, 4] = 0.5
        out, _ = tracker.run([borderline, EMPTY, EMPTY, borderline, CAR], WEIGHTS, max_age=0)
        self.assertEqual(out[0][0, 5], 1)
        self.assertEqual(len(out[3]), 0)
        self.assertEqual(out[4][0, 5], 2)

    @unittest.skipUnless((WEIGHTS / "rsta").is_dir(), "Run the data setup first")
    def test_real_models_cpu(self):
        frames = [CAR, CAR, EMPTY, CAR]
        out, stats = tracker.run(frames, WEIGHTS)
        self.assertEqual(out[0][0, 5], out[1][0, 5])
        self.assertEqual(stats["detections"], 3)
        for result in out:
            self.assertTrue(np.isfinite(result).all())


if __name__ == "__main__":
    unittest.main()
