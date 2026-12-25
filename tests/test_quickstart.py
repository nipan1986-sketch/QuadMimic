import json
import re
import runpy
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from quadmimic.agility import generate, side_state
from quadmimic.agility_probe import GRIDS
from quadmimic.catalog import JOINT_NAMES, ROOT, load
from quadmimic.contract import HOME, HZ, PROFILE, SCALE, SUBSTEPS, input_scales, sha
from quadmimic.features import JointOrder
from quadmimic.gait import Plant
from quadmimic.gait_eval import tracker
from quadmimic.pd_baseline import build
from quadmimic.quickstart import (
    TEST_VARIATION,
    TRAIN_VARIATIONS,
    TRANSITIONS,
    export,
    fit,
    load_actor,
    prepare_profile,
    run,
    training_rows,
    verify_run,
)


class SharedTrackerTests(unittest.TestCase):
    def test_probe_uses_distinct_interpolation_points_and_resets(self):
        variations = {*TRAIN_VARIATIONS, TEST_VARIATION}
        previous = set()
        for values, seeds in GRIDS.values():
            self.assertTrue(variations.isdisjoint(values))
            self.assertTrue(previous.isdisjoint(seeds))
            self.assertTrue(
                all(min(TRAIN_VARIATIONS) < v < max(TRAIN_VARIATIONS) for v in values)
            )
            self.assertEqual(len(set(seeds)), len(seeds))
            variations.update(values)
            previous.update(seeds)

    def test_recovery_starts_loaded_still_and_on_the_specified_side(self):
        cfg = load("ffr_aegis_ultra")
        model, _ = build(cfg)
        plant = Plant(model, cfg)
        d = plant.data
        skill = "recover_left"
        record, clip = generate(model, cfg, skill, variation=TEST_VARIATION)
        self.assertTrue(record["passed"])
        d.qpos[:] = clip["qpos"][0]
        d.qvel[:] = clip["qvel"][0]
        time_before = d.time
        self.assertTrue(side_state(plant, skill)["side_start"])
        self.assertFalse(side_state(plant, "recover_right")["side_start"])
        self.assertEqual(time_before, d.time)
        np.testing.assert_array_equal(d.qpos, clip["qpos"][0])
        np.testing.assert_array_equal(d.qvel, clip["qvel"][0])
        d.qvel[0] = 0.3
        self.assertFalse(side_state(plant, skill)["side_start"])
        d.qvel[:] = 0
        d.qpos[2] += 1.0
        self.assertFalse(side_state(plant, skill)["side_start"])

    def test_agility_split_and_go2_extension(self):
        cfg = load("go2")
        model, _ = build(cfg)
        self.assertNotIn(TEST_VARIATION, TRAIN_VARIATIONS)
        for v in (*TRAIN_VARIATIONS, TEST_VARIATION):
            record, clip = generate(model, cfg, "jump", variation=v)
            self.assertTrue(record["passed"], record)
            self.assertTrue((clip["target"][:, 2::3] < model.jnt_range[3::3, 1]).all())
        sample = {k: clip[k] for k in ("qpos", "qvel", "target")}
        with (
            patch("quadmimic.quickstart.clips", return_value=[]),
            patch("quadmimic.quickstart.reference_clip", return_value=sample) as author,
        ):
            names = [
                k
                for k, _ in training_rows(
                    model, cfg, JointOrder.from_indices(range(12)), agility=True
                )
            ]
        self.assertEqual(len(names), len(TRANSITIONS) * len(TRAIN_VARIATIONS))
        self.assertEqual(
            {c.args[3] for c in author.call_args_list}, set(TRAIN_VARIATIONS)
        )

    def test_colab_defaults_to_three_robot_jump(self):
        cells = json.loads((ROOT / "quickstart.ipynb").read_text())["cells"]
        training = "".join(cells[2]["source"]).split("subprocess.run(cmd")[0]
        with tempfile.TemporaryDirectory() as tmp:
            scope = {"Path": Path, "sys": sys}
            with patch("tempfile.mkdtemp", return_value=tmp):
                exec(training, scope)
            self.assertIn("--agility", scope["cmd"])
            self.assertEqual(scope["robots"], ["ffr_aegis_ultra", "go2", "l2f"])
            scope["tracker"] = {"agility": True}
            exec("".join(cells[4]["source"]).split("from IPython")[0], scope)
            self.assertEqual(scope["requested"], "jump")

    def test_notebook_repairs_incomplete_sparse_checkout_before_install(self):
        nb = json.loads((ROOT / "quickstart.ipynb").read_text())
        setup = "".join(
            next(c for c in nb["cells"] if c["cell_type"] == "code")["source"]
        )
        release = re.search(r'release = "(v[0-9.]+)"', setup).group(1)
        self.assertIn(
            f"blob/{release}/quickstart.ipynb", (ROOT / "README.md").read_text()
        )
        with tempfile.TemporaryDirectory() as tmp:
            cell = Path(tmp) / "notebook_setup.py"
            cell.write_text(setup)
            root = Path(tmp) / f"QuadMimic-{release}"
            (root / ".git").mkdir(parents=True)
            for name in ("quadmimic/quickstart.py", "configs/tracking.json"):
                (root / name).parent.mkdir()
                (root / name).touch()
            commands = []

            def run(cmd, *, cwd, check):
                self.assertEqual(cwd, root)
                self.assertTrue(check)
                commands.append(cmd)
                if cmd[:3] == ["git", "sparse-checkout", "set"]:
                    (root / "requirements-quickstart.txt").touch()
                    (root / "requirements.txt").touch()

            with (
                patch.object(Path, "cwd", return_value=Path(tmp)),
                patch("subprocess.run", side_effect=run),
            ):
                runpy.run_path(str(cell))
                self.assertEqual(
                    commands[0], ["git", "sparse-checkout", "init", "--cone"]
                )
                self.assertEqual(
                    commands[1],
                    ["git", "sparse-checkout", "set", "quadmimic", "configs"],
                )
                self.assertIn("pip", commands[2])
                commands.clear()
                runpy.run_path(str(cell))
                self.assertEqual(len(commands), 1)
                self.assertIn("pip", commands[0])

    def test_joint_gather_preserves_base_and_previous_action(self):
        # Not self-inverse: interchanging the gather and its inverse must fail.
        idx = np.roll(np.arange(12), 3)
        order = JointOrder.from_indices(idx)
        q, v = np.arange(19.0), np.arange(18.0)
        np.testing.assert_array_equal(q[order.qpos][:7], q[:7])
        np.testing.assert_array_equal(v[order.qvel][:6], v[:6])
        actor = Mock()
        actor.run.return_value = [np.arange(12, dtype=np.float32)[None]]
        predict = tracker(actor, order=order)
        data = SimpleNamespace(qpos=q, qvel=v)
        target = predict(data, np.zeros(340))
        np.testing.assert_allclose(target[idx], HOME + SCALE * np.arange(12))
        predict(data, np.zeros(340))
        h = actor.run.call_args.args[1]["history"][0]
        np.testing.assert_allclose(h[108:120], q[7:][idx] - HOME)
        np.testing.assert_array_equal(h[228:240], v[6:][idx])
        np.testing.assert_array_equal(h[-12:], np.arange(12))
        for bad in (np.zeros(12, dtype=int), np.arange(13), np.arange(12.0)):
            with self.assertRaises(ValueError):
                JointOrder.from_indices(bad)

    def test_training_excludes_all_holdouts(self):
        order = JointOrder.from_indices(range(12))
        ref = {"qpos": np.zeros((5, 19)), "qvel": np.zeros((5, 18))}
        ref["qpos"][:, 3] = 1
        demo = (ref, np.tile(HOME, (5, 1)), {})
        with patch("quadmimic.quickstart.demonstration", return_value=demo) as teacher:
            names = {name for name, _ in training_rows(None, None, order)}
        self.assertEqual(len(names), 22)
        self.assertEqual(teacher.call_count, 22)
        self.assertTrue(
            names.isdisjoint(
                {"walk", "left", "right", "routine", "offer", "route", "crouch"}
            )
        )

    @unittest.skipUnless(
        find_spec("onnx") and find_spec("onnxruntime"), "Quickstart dependencies"
    )
    def test_onnx_matches_numpy_for_new_states(self):
        rng = np.random.default_rng(7)
        history = rng.standard_normal((100, 420)).astype("f")
        goals = rng.standard_normal((100, 340)).astype("f")
        actions = history[:, :12] + goals[:, 24:36]
        w, b = fit([(history[:-2], goals[:-2], actions[:-2])])
        h, g = input_scales()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "actor.onnx"
            export(path, w, b)
            net = load_actor(path)
            self.assertEqual(net.get_providers(), ["CPUExecutionProvider"])
            observed = []
            for hist in history[-2:]:
                out = net.run(None, {"history": hist[None], "goal": goals[-1:]})[0][0]
                expected = np.r_[hist * h, goals[-1] * g] @ w + b
                np.testing.assert_allclose(out, expected, rtol=2e-5, atol=2e-5)
                observed.append(out)
            self.assertGreater(np.linalg.norm(observed[0] - observed[1]), 0.01)

    def test_replay_rejects_different_model_and_joint_layout(self):
        name = "ffr_aegis_ultra"
        *_, identity = prepare_profile(name)
        for field in ("native_joints", "policy_from_native", "urdf_sha256"):
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "URDF or joint"),
            ):
                prepare_profile(
                    name, previous={**identity, field: identity[field][::-1]}
                )

    def test_replay_rejects_changed_actor_and_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "actor.onnx"
            path.write_bytes(b"fixture")
            info = {
                "actor_sha256": sha(path),
                "robots": {"go2": {}},
                "canonical_joints": list(JOINT_NAMES),
                "policy_hz": HZ,
                "physics_hz": HZ * SUBSTEPS,
                "simulation_pd": PROFILE["simulation_pd"],
                "hardware_deployment_authorized": False,
                "tracking_config_sha256": sha(ROOT / "configs/tracking.json"),
            }
            report = folder / "report.json"
            report.write_text(json.dumps(info))
            self.assertEqual(verify_run(folder), info)
            for key in ("policy_hz", "physics_hz", "simulation_pd"):
                report.write_text(json.dumps({**info, key: None}))
                with self.assertRaises(ValueError):
                    verify_run(folder)
            report.write_text(json.dumps(info))
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_run(folder)
            info.update(actor_sha256=sha(path), tracking_config_sha256="other")
            report.write_text(json.dumps(info))
            with self.assertRaises(ValueError):
                verify_run(folder)

    def test_bad_requests_fail_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            for robots in (["l2"], ["go2", "go2"], ["l2_ultra"]):
                with self.assertRaises(ValueError):
                    run(robots, Path(tmp))
            with self.assertRaises(FileExistsError):
                run(["go2"], Path(tmp))
            with self.assertRaises(ValueError):
                run(["go2"], Path(tmp), seeds=(1, 1))
