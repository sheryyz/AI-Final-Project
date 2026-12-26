"""KITTI stratification tests without images or downloaded weights."""
from collections import Counter
from types import SimpleNamespace
import unittest

import numpy as np
from trackeval.metrics import CLEAR

from vehicle.strata_tracking import (
    COMBINED, TOTAL, _check, _occlusions, _row, count_sequence,
)


class TrackingStrataTests(unittest.TestCase):
    def test_competition_across_groups_and_switch_destination(self):
        # At t=1 a single box overlaps the two GT cars. It stays with car 0
        # because of continuity, even though the IoU with car 1 is higher.
        data = dict(
            num_gt_ids=2, num_tracker_ids=3, num_gt_dets=6,
            num_tracker_dets=5, num_timesteps=3,
            gt_ids=[np.array([0, 1])] * 3,
            gt_dets=[np.array([[1, 2, 51, h + 2], [1, 2, 51, 42]]) for h in (39, 40, 80)],
            tracker_ids=[np.array([0, 1]), np.array([0]), np.array([0, 2])],
            similarity_scores=[np.eye(2), np.array([[0.51], [0.9]]), np.eye(2) * 0.5],
        )
        counts = count_sequence(data, [[0, 1], [0, 2], [0, 0]])
        reference = CLEAR({"PRINT_CONFIG": False}).eval_sequence(data)
        _check(counts[TOTAL], reference)
        self.assertEqual((counts[TOTAL]["gt"], counts[TOTAL]["matched"]), (6, 5))
        self.assertEqual(counts["2", "medium"]["matched"], 0)
        self.assertEqual(counts["0", "medium"]["idsw_after_gap"], 1)
        self.assertEqual(counts["1", "medium"]["idsw"], 0)
        self.assertEqual(counts["ALL", "large"]["gt"], 1)
        self.assertEqual(counts["ALL", "small"]["gt"], 1)
        for occ, size in [(True, False), (False, True), (True, True)]:
            aggregate = Counter()
            for (o, h), cell in counts.items():
                if (o != "ALL") == occ and (h != "ALL") == size:
                    aggregate.update(cell)
            self.assertEqual(aggregate, counts[TOTAL])

    def test_rematch_to_same_id_after_empty_frames(self):
        data = dict(gt_ids=[np.array([0])] * 3,
                    gt_dets=[np.array([[1, 1, 65, 65]])] * 3,
                    tracker_ids=[np.array([0]), np.array([], dtype=int), np.array([0, 1])],
                    similarity_scores=[np.ones((1, 1)), np.empty((1, 0)), np.array([[0.7, 0.8]])])
        counts = count_sequence(data, [[0], [1], [2]])
        self.assertEqual(counts[TOTAL]["matched"], 2)
        self.assertEqual(counts["2", "ALL"]["rematched_after_gap"], 1)
        self.assertEqual(counts[TOTAL]["idsw"], 0)

    def test_metadata_alignment_with_identical_boxes(self):
        dataset = SimpleNamespace(class_name_to_class_id={"car": 1},
                                  max_truncation=0, max_occlusion=2)
        raw = dict(gt_ids=[np.array([73, 14, 56, 2, 19])],
                   gt_dets=[np.tile([0, 0, 70, 35], (5, 1))],
                   gt_classes=[np.array([1, 2, 1, 1, 1])],
                   gt_extras=[dict(truncation=np.array([0, 0, 1, 0, 0]),
                                   occlusion=np.array([2, 0, 1, 0, 3]))])
        data = dict(seq="example", gt_ids=[np.array([1, 0])],
                    gt_dets=[np.tile([0, 0, 70, 35], (2, 1))])
        self.assertEqual(next(_occlusions(dataset, raw, data)).tolist(), [2, 0])
        data["gt_ids"] = [np.array([0, 1])]
        with self.assertRaisesRegex(ValueError, "GT alignment"):
            list(_occlusions(dataset, raw, data))

    def test_pooled_counts_and_undefined_rates(self):
        args = ("permatrack", "baseline", COMBINED, TOTAL)
        seq1 = Counter(gt=10, matched=10, idsw=1)
        seq2 = Counter(gt=90, matched=0, idsw=0)
        pooled = _row(*args, seq1 + seq2)
        self.assertEqual((pooled["recall"], pooled["missed"], pooled["idsw_per_1000"]),
                         (10.0, 90, 100.0))
        self.assertEqual(_row(*args, seq2)["idsw_per_1000"], "")
        self.assertEqual(_row(*args, Counter())["recall"], "")
        ref = dict(CLR_TP=10, CLR_FN=90, IDSW=0, source=args[0], method=args[1], sequence=args[2])
        with self.assertRaisesRegex(ValueError, "disagree"):
            _check(seq1 + seq2, ref)
