import csv
import json
import tempfile
import unittest
from dataclasses import asdict
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from quadmimic.contract import KD, KP
from quadmimic.identify import ALPHA, envelope, read_profiles
from quadmimic.quickstart import prepare_profile
from quadmimic.robust_motion import ARMS, METRICS, lead, plant, summarize, write_trials
from quadmimic.sysid import Parameters


class RobustMotionTests(unittest.TestCase):
    def test_lead_has_no_wraparound(self):
        commands = np.tile(np.arange(10.)[:, None], (1, 12))
        y = lead(commands, 15)
        self.assertEqual(y.shape, commands.shape)
        self.assertAlmostEqual(y[0, 0], (15+(1-ALPHA)/ALPHA)/10)
        np.testing.assert_array_equal(y[-2:], np.full((2, 12), 9.))
        np.testing.assert_array_equal(commands[:, 0], np.arange(10.))

    def test_ensemble_integrity_and_transfer_boundary(self):
        profiles = [Parameters(), Parameters(delay_ticks=3)]
        doc = dict(robot="go2", urdf_sha256="xyz", protocol="synthetic-v1",
                   hardware_authorized=False, alpha=ALPHA, kp=KP, kd=KD,
                   spans=envelope(profiles), runs=[
                       dict(fit=dict(seed=i, parameters=asdict(p)))
                       for i, p in enumerate(profiles)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"data.json"
            path.write_text(json.dumps(doc))
            fitted = read_profiles(path, "go2", "xyz")
            self.assertEqual([p.delay_ticks for p in fitted], [0, 3])
            for robot, digest in (("l2f", "xyz"), ("go2", "wrong")):
                with self.assertRaises(ValueError):
                    read_profiles(path, robot, digest)
            doc["runs"][1]["fit"]["seed"] = 0
            path.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                read_profiles(path, "go2", "xyz")

    def test_reference_model_is_never_reconfigured(self):
        model, _, order, _ = prepare_profile("ffr_aegis_ultra")
        old = model.dof_armature.copy()
        profile = Parameters(armature_kgm2=(.001, .002, .003))
        proxy = plant(model, order, profile)
        np.testing.assert_array_equal(model.dof_armature, old)
        np.testing.assert_array_equal(proxy.dof_armature[:6], old[:6])
        np.testing.assert_allclose(proxy.dof_armature[order.joints+6], np.tile(profile.armature_kgm2, 4))
        self.assertFalse(np.array_equal(proxy.dof_invweight0, model.dof_invweight0))

    def test_faults_are_not_dropped(self):
        trials = [{"arm": "nominal"}, {"arm": "nominal", "fault": "fall"}]
        result = summarize(trials)
        self.assertEqual(result["nominal"], {"trials": 2, "faults": 1})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"trials.csv"
            write_trials(path, "go2", trials)
            with path.open(newline="") as f:
                self.assertEqual([r["fault"] for r in csv.DictReader(f)], ["", "fall"])

    def test_published_trials_are_paired(self):
        root = Path(__file__).resolve().parents[1]/"results"
        expected = set(product(("walk", "left", "right", "route"), (6, 10, 14),
                               range(101, 106), ARMS))
        for robot, filename in [("go2", "m16-go2.csv"), ("ffr_aegis_ultra", "m16-aegis.csv")]:
            with (root/filename).open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), len(expected))
            self.assertEqual({(r["skill"], int(r["delay_ms"]), int(r["seed"]), r["arm"])
                              for r in rows}, expected)
            self.assertTrue(all(r["robot"] == robot and not r["fault"] for r in rows))
            self.assertTrue(np.isfinite([[float(r[k]) for k in METRICS] for r in rows]).all())

    def test_notebook_cells_compile(self):
        doc = json.loads((Path(__file__).resolve().parents[1]/"robust_motion.ipynb").read_text())
        for i, cell in enumerate(doc["cells"]):
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"cell_{i}", "exec")

    def test_notebook_sparse_checkout_keeps_root_requirements(self):
        doc = json.loads((Path(__file__).resolve().parents[1]/"robust_motion.ipynb").read_text())
        setup = "".join(next(c for c in doc["cells"] if c["cell_type"] == "code")["source"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"QuadMimic"
            scope = {}
            commands = []

            def run(cmd, **kwargs):
                commands.append(cmd)
                if cmd[:3] == ["git", "sparse-checkout", "set"]:
                    self.assertEqual(kwargs["cwd"], root)
                    for name in scope["required"]:
                        (root/name).parent.mkdir(parents=True, exist_ok=True)
                        (root/name).touch()

            with (patch.object(Path, "cwd", return_value=Path(tmp)),
                  patch("tempfile.mkdtemp", return_value=tmp),
                  patch("subprocess.run", side_effect=run)):
                exec(setup, scope)
            self.assertEqual(commands[0][:2], ["git", "clone"])
            self.assertEqual(commands[1], ["git", "sparse-checkout", "init", "--cone"])
            self.assertEqual(commands[2], ["git", "sparse-checkout", "set", "quadmimic", "configs"])
            self.assertIn("requirements-robust.txt", commands[3])
            (root/"requirements-sysid.txt").unlink()
            with (patch.object(Path, "cwd", return_value=Path(tmp)),
                  patch("tempfile.mkdtemp", return_value=tmp),
                  patch("subprocess.run") as cmd):
                with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                    exec(setup, {})
                self.assertNotIn("pip", [part for call in cmd.call_args_list for part in call.args[0]])
