import json
import re
import runpy
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from quadmimic.catalog import JOINT_NAMES, ROOT
from quadmimic.contract import HOME, SCALE, input_scales, sha
from quadmimic.features import JointOrder
from quadmimic.gait_eval import tracker
from quadmimic.quickstart import export, fit, load_actor, run, training_rows, verify_run


class SharedTrackerTests(unittest.TestCase):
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

    def test_replay_rejects_changed_actor_and_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "actor.onnx"
            path.write_bytes(b"fixture")
            info = {
                "actor_sha256": sha(path),
                "robots": {"go2": {}},
                "canonical_joints": list(JOINT_NAMES),
                "hardware_deployment_authorized": False,
                "tracking_config_sha256": sha(ROOT / "configs/tracking.json"),
            }
            report = folder / "report.json"
            report.write_text(json.dumps(info))
            self.assertEqual(verify_run(folder), info)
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
