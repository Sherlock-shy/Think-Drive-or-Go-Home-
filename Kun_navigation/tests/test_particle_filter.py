import unittest

import numpy as np

from navigation.particle_filter import ParticleFilter


class ParticleFilterTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.array([[100, 100, 100, 100, 100], [100, 0, 0, 0, 100], [100, -1, 0, 0, 100]])
        self.pf = ParticleFilter(self.grid, 1, count=2, seed=7)

    def test_body_frame_motion(self):
        self.pf.particles[:] = [1.5, 1.5, np.pi/2]
        self.pf.predict(1, 0.25, 0, 0, 0)
        np.testing.assert_allclose(self.pf.particles[0], [1.25, 2.5, np.pi/2])

    def test_scan_favours_matching_pose(self):
        self.pf.particles[:] = [[3.5, 1.5, 0], [2.5, 1.5, 0]]
        self.pf.update([0], [0.75], 5)
        self.assertGreater(self.pf.weights[0], self.pf.weights[1])
        self.assertAlmostEqual(self.pf.weights.sum(), 1)
        np.testing.assert_allclose(self.pf.estimate(), [3.5, 1.5, 0])

    def test_no_returns_keep_prior(self):
        self.pf.weights[:] = [0.2, 0.8]
        self.pf.update([0, 1, 2], [np.inf, np.nan, 5], 5)
        np.testing.assert_allclose(self.pf.weights, [0.2, 0.8])

    def test_unknown_pose_excluded(self):
        self.pf.particles[0] = [1.5, 2.5, 0]
        self.pf.update([], [], 5)
        np.testing.assert_allclose(self.pf.weights, [0, 1])
        self.pf.resample()
        np.testing.assert_allclose(self.pf.particles[0], self.pf.particles[1])

    def test_retry_after_all_particles_lost(self):
        self.pf.particles[:, 0] = -1
        with self.assertRaises(ValueError):
            self.pf.update([], [], 5)
        self.assertEqual(self.pf.inject_random(1), 2)
        self.pf.update([], [], 5)
        np.testing.assert_allclose(self.pf.weights, [0.5, 0.5])

    def test_partial_injection_and_invalid_input(self):
        before = self.pf.particles.copy()
        self.assertEqual(self.pf.inject_random(0), 0)
        np.testing.assert_array_equal(before, self.pf.particles)
        self.assertEqual(self.pf.inject_random(0.5), 1)
        self.assertEqual(np.sum(np.any(before != self.pf.particles, axis=1)), 1)
        with self.assertRaises(ValueError):
            self.pf.inject_random(1.1)
        with self.assertRaises(ValueError):
            self.pf.update([0], [], 5)
