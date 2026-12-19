import unittest

import numpy as np

from quadmimic.catalog import load
from quadmimic.features import HOME, SCALE, examples, goals, gravity
from quadmimic.gait import ROBOTS, commands, motions, path_of


class GaitTests(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros((12, 19))
        self.q[:, 3] = 1.0
        self.q[:, 7:] = HOME
        self.v = np.zeros((12, 18))

    def test_interface_and_history(self):
        target = HOME + SCALE * np.arange(12)[:, None]
        self.q[:, 7] = np.arange(12)
        obs, goal, action = examples({"qpos": self.q, "qvel": self.v, "target": target})
        self.assertEqual(obs.shape, (12, 420))
        self.assertEqual(goal.shape, (12, 340))
        self.assertEqual(action.shape, (12, 12))
        np.testing.assert_array_equal(obs[0, 300:], 0)
        np.testing.assert_array_equal(obs[11, :120:12], np.arange(2, 12))
        np.testing.assert_array_equal(obs[11, 300::12], np.arange(1, 11))
        np.testing.assert_array_equal(goal[8, ::34], [8, 9, 10] + [11] * 7)
        for robot in ROBOTS:
            np.testing.assert_allclose(HOME, np.tile(load(robot).home, 4))

    def test_yaw_relative_velocity(self):
        self.q[:, [3, 6]] = np.sqrt(0.5)
        self.v[:, 1] = 2.0
        np.testing.assert_allclose(gravity(self.q)[0], [0, 0, -1])
        np.testing.assert_allclose(goals(self.q, self.v)[0, 30:33], [2, 0, 0], atol=1e-6)
        np.testing.assert_allclose(path_of(self.q)[:, 3], np.pi / 2)

    def test_clip_split(self):
        train = [s for split, _, s in motions() if split == "train"]
        held = {name: s for split, name, s in motions() if split == "holdout"}
        self.assertEqual(sum(len(commands(s)) for s in train), 3700)
        self.assertEqual(set(held), {"walk", "left", "right", "route"})
        self.assertEqual(len(commands(held["route"])), 475)
        for segments in held.values():
            self.assertNotIn(segments, train)
