"""Deterministic unit tests for the frame-by-frame vehicle motion prior."""
import unittest

import numpy as np

from vehicle.motion import Motion


CAR = np.array([100., 120., 200., 170.])


class MotionTests(unittest.TestCase):
    def test_zero_initial_velocity_and_independent_return_values(self):
        box = CAR.copy()
        motion = Motion(box)
        box[:] = 0
        first = motion.predict()
        np.testing.assert_allclose(first, CAR)
        first[:] = 0
        np.testing.assert_allclose(motion.box, CAR)
        self.assertGreater(motion.uncertainty, Motion(CAR).uncertainty)

    def test_velocity_learned_then_extrapolated_through_misses(self):
        step = np.array([5., -2., 5., -2.])
        motion = Motion(CAR)
        for t in range(1, 21):
            motion.predict()
            motion.update(CAR + t * step)
        sigma = motion.uncertainty
        for t in range(21, 29):
            np.testing.assert_allclose(motion.predict(), CAR + t * step, atol=0.1)
            self.assertGreater(motion.uncertainty, sigma)
            sigma = motion.uncertainty
        motion.update(CAR + 28 * step)
        self.assertLess(motion.uncertainty, sigma)

    def test_weak_measurement_moves_box_less_and_leaves_more_uncertainty(self):
        strong, weak = Motion(CAR), Motion(CAR)
        shifted = CAR + [20, 0, 20, 0]
        for motion in (strong, weak):
            motion.predict()
        strong.update(shifted)
        weak.update(shifted, weak=True)
        self.assertLess(CAR[0], weak.box[0])
        self.assertLess(weak.box[0], strong.box[0])
        self.assertLess(strong.box[0], shifted[0])
        self.assertLess(strong.uncertainty, weak.uncertainty)
        self.assertLess(weak.predict()[0], strong.predict()[0])

    def test_scale_equivariance_for_non_tiny_boxes(self):
        small, large = Motion(CAR), Motion(CAR * 3)
        for t in range(1, 10):
            measured = CAR + t * np.array([1., 2., 3., 4.])
            small.predict()
            large.predict()
            small.update(measured)
            large.update(3 * measured)
            np.testing.assert_allclose(large.box, 3 * small.box)
            self.assertAlmostEqual(large.uncertainty, 3 * small.uncertainty)

    def test_shrinking_box_stays_positive_and_recovers_after_long_gap(self):
        motion = Motion(CAR)
        for t in range(1, 10):
            motion.predict()
            motion.update(CAR + t * np.array([5., 2., -5., -2.]))
        for _ in range(100):
            box = motion.predict()
            self.assertTrue(np.isfinite(box).all())
            self.assertTrue((box[2:] > box[:2]).all())
        motion.update(CAR)
        np.testing.assert_allclose(motion.box, CAR, atol=0.1)
        self.assertGreater(motion.uncertainty, 0)

    def test_degenerate_boxes_and_invalid_inputs(self):
        motion = Motion(np.zeros(4))
        for _ in range(20):
            motion.predict()
            motion.update(np.zeros(4))
        self.assertTrue(0 < motion.uncertainty < np.inf)
        before = motion.box
        for bad in ([1, 2, 3], [1, 2, 0, 3], [0, 1, 2, np.nan], [0, 1, np.inf, 2]):
            with self.assertRaises(ValueError):
                Motion(bad)
            with self.assertRaises(ValueError):
                motion.update(bad)
            np.testing.assert_array_equal(motion.box, before)
