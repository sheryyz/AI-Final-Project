"""Exercise the online association cascade without weights or KITTI files."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from vehicle import reconnect, tracker
from vehicle.reconnect import MAX_WEAK, Policy


EMPTY = np.empty((0, 5))


def car(x=0, score=.9):
    return np.array([[x, 0, x + 60, 30, score]])


def affinity(stage, tracks, boxes, t, fps):
    # Strong overlap passes stage one, moderate overlap only stage two.
    overlap = tracker._iou(tracks, boxes)
    return np.select([overlap >= .75, overlap >= .25], [.9, .1], default=-.95)


class ReconnectTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("sys.modules", torch=Mock(spec=["set_num_threads"])))
        for module in (tracker, reconnect):
            self.enterContext(patch.object(module, "_load_stage", return_value=(None, 8)))
            self.enterContext(patch.object(module, "_scores", new=affinity))

    def test_invalid_policy_rejected_before_processing_frames(self):
        for bad in (dict(low=.09), dict(low=.5), dict(motion=-.1), dict(motion=np.inf),
                    dict(lifetime=9), dict(lifetime=12.5), dict(lifetime=np.nan)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Policy(**bad)

    def test_disabled_matches_baseline_including_birth_and_gap_boundaries(self):
        # Exactly .50 starts an ID at frame zero only. Nine misses are
        # recoverable by the original tracker at 10 Hz, ten are not.
        frames = [np.vstack((car(score=.5), car(200), car(400, .3))),
                  np.vstack((car(200), car(20), car(400, .5))),
                  *([EMPTY] * 9), car(20), *([EMPTY] * 10), car(20)]
        ref, ref_stats = tracker.run(frames, ".")
        out, stats = reconnect.run(frames, ".", Policy())
        self.assertEqual(ref_stats["stage2_matches"], 1)
        for actual, expected in zip(out, ref, strict=True):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual([out[t][:, 5].tolist() for t in (1, 11, 22)], [[2, 1], [1], [3]])
        self.assertEqual(stats["tracks_created"], ref_stats["tracks_created"])

    def test_weak_detections_only_continue_unmatched_tracks_one_to_one(self):
        frames = [car(score=.3), np.vstack((car(), car(18))),
                  car(1, .3),  # Both tracks could claim this observation.
                  np.vstack((car(), car(18, .2), car(19, .3), car(300, .4))),
                  np.vstack((car(1, .19), car(18, .19)))]
        out, stats = reconnect.run(frames, ".", Policy(low=.2))
        self.assertEqual([len(x) for x in out], [0, 2, 1, 2, 0])
        self.assertEqual(out[2][0, 5], 1)
        self.assertEqual(out[3][:, 5].tolist(), [1, 2])
        self.assertEqual(out[3][1, 0], 18)
        self.assertEqual(stats["tracks_created"], 2)
        self.assertEqual(stats["weak_matches"], 2)

    def test_silent_pass_preserves_history_but_emits_no_weak_boxes(self):
        frames = [car(), *([car(score=.3)] * 12), car()]
        shown, s = reconnect.run(frames, ".", Policy(low=.2))
        silent, q = reconnect.run(frames, ".", Policy(low=.2, emit=False))
        self.assertEqual((s["weak_matches"], q["weak_matches"]), (12, 12))
        self.assertEqual((s["weak_emitted"], q["weak_emitted"]), (12, 0))
        self.assertTrue(all(len(x) == 0 for x in silent[1:-1]))
        self.assertTrue(all(x[0, 5] == 1 for x in shown))
        np.testing.assert_array_equal(silent[-1], shown[-1])

    def test_weak_evidence_requires_fresh_high_observations(self):
        low = car(score=.25)
        frames = [car(), *([low] * (MAX_WEAK + 1)), car(), low]
        out, stats = reconnect.run(frames, ".", Policy(low=.2))
        self.assertEqual(stats["weak_matches"], MAX_WEAK + 1)
        self.assertEqual(len(out[MAX_WEAK + 1]), 0)
        self.assertEqual(out[-1][0, 5], 1)

    def test_motion_resolves_close_scores_without_reusing_detections(self):
        frame = np.vstack((car(), car(200)))
        # The model slightly prefers swapping two stationary cars' IDs.
        with patch.object(reconnect, "_scores", return_value=np.array([[.5, .55], [.55, .5]])):
            plain, _ = reconnect.run([frame, frame], ".", Policy())
            motion, stats = reconnect.run([frame, frame], ".", Policy(motion=.5))
        self.assertEqual(plain[1][:, 5].tolist(), [2, 1])
        self.assertEqual(motion[1][:, 5].tolist(), [1, 2])
        self.assertEqual(stats["motion_changes"], 1)

    def test_lifetime_depends_on_full_confidence_observations(self):
        for hits, gap, expected in [(1, 3, 1), (1, 4, 2), (4, 10, 2), (5, 12, 1), (5, 13, 2)]:
            with self.subTest(hits=hits, gap=gap):
                frames = [car()] * hits + [EMPTY] * gap + [car()]
                out, stats = reconnect.run(frames, ".", Policy(lifetime=12))
                self.assertEqual(out[-1][0, 5], expected)
                self.assertEqual(stats["dormant_recoveries"], int(hits == 5 and gap == 12))

    def test_followup_does_not_penalize_a_missed_track_for_drift(self):
        candidate = car(200)
        active, missed = [reconnect.Track(i, 0, car()[0], 4, True) for i in (1, 2)]
        missed.misses = 1
        raw = np.array([[.3], [.3]])
        plain = reconnect.fuse(raw, [active, missed], candidate, 1.)
        after_gap = reconnect.fuse(raw, [active, missed], candidate, 1., gap_support=True)
        self.assertLess(plain[1, 0], .3)
        self.assertEqual(after_gap[0, 0], plain[0, 0])
        self.assertEqual(after_gap[1, 0], .3)
        close = reconnect.fuse(raw, [active, missed], car(), 1., gap_support=True)
        self.assertGreater(close[1, 0], .3)

    def test_dormant_track_cannot_take_weak_box_or_displace_active_track(self):
        # Track 1 is dormant. A shifted high box creates track 2, which then
        # gets priority even when track 1 would overlap the next box better.
        frames = [car()] * 5 + [EMPTY] * 10 + [car(score=.3), car(23), car()]
        out, stats = reconnect.run(frames, ".", Policy(low=.2, lifetime=15))
        self.assertEqual(len(out[-3]), 0)
        self.assertEqual([out[-2][0, 5], out[-1][0, 5]], [2, 2])
        self.assertEqual(stats["dormant_recoveries"], 0)

    def test_online_stream_is_processed_before_reading_the_next_frame(self):
        with patch.object(reconnect, "_scores", wraps=affinity) as scores:
            def stream():
                yield car()
                yield car(1)
                self.assertEqual(scores.call_count, 1)
                yield car(2, .25)
                yield car(3)

            policy = Policy(low=.2, motion=.3, lifetime=12)
            out, _ = reconnect.run(stream(), ".", policy)
        prefix, _ = reconnect.run([car(), car(1), car(2, .25)], ".", policy)
        for actual, expected in zip(out[:-1], prefix, strict=True):
            np.testing.assert_array_equal(actual, expected)
