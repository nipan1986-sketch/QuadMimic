import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from quadmimic.catalog import ROOT, load
from quadmimic.gait import OUT, ROBOTS
from quadmimic.m6 import ACT, OBS, PROFILES, STRIDE, Adapter, Episode
from quadmimic.m6_eval import Actor, evaluate
from quadmimic.m6_train import COURSES, shaping
from quadmimic.pd_baseline import build
from quadmimic.terrain import Terrain, episode
from quadmimic.wheel import chassis, trial


class SharedPolicyTests(unittest.TestCase):
    def test_name_mapping_and_interpolation(self):
        for name in ROBOTS:
            cfg = load(name)
            m, _ = build(cfg)
            a = Adapter(name, SimpleNamespace(cfg=cfg, model=m))
            q = np.arange(12, dtype=float)
            np.testing.assert_array_equal(a(q, None, 1), q)
            u = np.zeros(ACT)
            u[2] = np.arctanh(0.5)
            u[12:] = 1.0
            a.set(u)
            np.testing.assert_array_equal(a.action[12:], 0)
            expected = np.zeros(12)
            for joint, val in zip(cfg.legs["FL"][1:3], (0.065, -0.13)):
                expected[m.joint(joint).qposadr[0] - 7] = val
            for tick in range(1, STRIDE + 1):
                np.testing.assert_allclose(a(q, None, 1), q + expected * tick / STRIDE)
            np.testing.assert_array_equal(a(q, None, 0), q)
            for bad in (np.zeros(12), np.full(ACT, np.nan)):
                with self.assertRaises(ValueError):
                    a.set(bad)

    @unittest.skipUnless(
        (ROOT / "assets/source/genisom_l2_w_ultra").is_dir(), "Optional wheel assets"
    )
    def test_wheel_braking_and_zero_baseline(self):
        t = Terrain("flat", 0)
        a = Adapter("l2_ultra", chassis(t))
        a.set(np.r_[np.zeros(12), np.ones(4)])
        target = np.zeros(16)
        out = a(target, None, 1.0)
        np.testing.assert_array_equal(out[:12], 0.0)
        np.testing.assert_allclose(out[12:], 2 * np.tanh(1) / STRIDE)
        np.testing.assert_array_equal(a(target, None, 0), target)
        base = trial(("fast", t, 903001, None))
        shared = evaluate(("l2_ultra", "flat", 0, 903001, None))
        self.assertAlmostEqual(base["rear"], shared["last_foot_x"], places=7)
        self.assertEqual(base["passed"], shared["passed"])

    @unittest.skipUnless(
        all((OUT.with_name("skills") / n / "actor.onnx").is_file() for n in PROFILES[:-1]),
        "Optional M3 trackers",
    )
    def test_point_zero_baseline(self):
        for name in PROFILES[:-1]:
            task = (name, "flat", 0, 903001, None)
            self.assertEqual(Episode(*task[:-1]).obs().shape, (OBS,))
            base = episode(task)
            shared = evaluate(task)
            for key in ("passed", "reason", "delay_ms", "push_n", "onset", "friction"):
                self.assertEqual(base[key], shared[key])
            self.assertAlmostEqual(base["last_foot_x"], shared["last_foot_x"], places=7)

    def test_branch_shaping(self):
        for courses, probs in COURSES.values():
            self.assertAlmostEqual(sum(probs), 1)
            self.assertEqual(len(courses), len(probs))
        ep = SimpleNamespace(
            terrain=Terrain("stairs", 0.04),
            tick=100,
            adapter=SimpleNamespace(feet=list(range(4)), vel=np.arange(16)),
            data=SimpleNamespace(xpos=np.tile([0.35, 0, 0.03], (4, 1)), qvel=np.ones(16)),
        )
        self.assertEqual(shaping(ep, "shared"), 0)
        self.assertLess(shaping(ep, "point"), 0)
        ep.data.xpos[:, 2] = 0.10
        self.assertEqual(shaping(ep, "point"), 0)
        self.assertEqual(shaping(ep, "wheel"), 0)
        ep.tick = 180
        self.assertLess(shaping(ep, "wheel"), 0)
        ep.data.qvel[:] = 0
        self.assertEqual(shaping(ep, "wheel"), 0)

    def test_actor_contract(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "actor.npz"
            params = {
                f"p{i}": np.zeros(s)
                for i, s in enumerate(((128, OBS), (128,), (64, 128), (64,), (ACT, 64), (ACT,)))
            }
            params.update(robots=PROFILES, inputs=np.zeros((2, OBS)), outputs=np.zeros((2, ACT)))
            np.savez(p, **params)
            np.testing.assert_array_equal(Actor(p)(np.zeros(OBS)), np.zeros(ACT))
            self.assertEqual(Actor(p).profiles, PROFILES)
            standard = p.with_name("standard.npz")
            np.savez(standard, branch="wheel_l2", **(params | {"robots": (*PROFILES[:-1], "l2")}))
            self.assertEqual(Actor(standard).profiles, ("l2",))
            with self.assertRaisesRegex(ValueError, "does not support"):
                Actor(standard).settings("l2_ultra")
            with self.assertRaisesRegex(ValueError, "does not support"):
                Actor(p).settings("l2")
            for branch, unsupported in [("point", "l2_ultra"), ("wheel", "go2")]:
                path = p.with_name(branch + ".npz")
                np.savez(path, branch=branch, **params)
                with self.assertRaisesRegex(ValueError, "does not support"):
                    evaluate((unsupported, "flat", 0, 903001, path))
            for change in (
                {"branch": "unknown"},
                {"branch": "wheel_l2"},
                {"robots": PROFILES[::-1]},
                {"p5": np.zeros(12)},
                {"inputs": np.full((2, OBS), np.nan)},
            ):
                np.savez(p, **(params | change))
                with self.assertRaises(ValueError):
                    Actor(p)
            np.savez(p, **(params | {"outputs": np.ones((2, ACT))}))
            with self.assertRaises(AssertionError):
                Actor(p)
