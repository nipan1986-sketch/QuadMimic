import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import mujoco as mj
import numpy as np

from quadmimic.catalog import load
from quadmimic.sysid import Parameters, Replay, Rig, Trial, filtered, fit
from quadmimic.sysid_lab import build_rig, datasets, read_trial, save_trial


def fixture():
    bodies = "".join(
        f'<body><joint name="j{i}"/><geom type="sphere" size=".1" mass="1" '
        'contype="0" conaffinity="0"/></body>' for i in range(12))
    model = mj.MjModel.from_xml_string(f"<mujoco><worldbody>{bodies}</worldbody></mujoco>")
    return Rig(model, [f"j{i}" for i in reversed(range(12))], alpha=1.)


class IdentificationTests(unittest.TestCase):
    def test_delay_permutation_and_reset(self):
        rig = fixture()
        x = np.zeros((6, 12))
        x[1:, 2] = .1
        origin = np.zeros(12)
        def run(params):
            return rig.simulate(params, filtered(x, 1.), origin, origin)[0]
        direct = run(Parameters())
        delayed = run(Parameters(delay_ticks=2))
        self.assertGreater(direct[2, 2], 0)
        np.testing.assert_allclose(delayed[:4], 0)
        np.testing.assert_allclose(delayed[2:], direct[:-2])
        np.testing.assert_allclose(np.delete(direct, 2, axis=1), 0)
        before = rig.model.dof_invweight0.copy()
        run(Parameters(armature_kgm2=(0., 0., .003)))
        self.assertLess(rig.model.dof_invweight0[rig.indices[2]], before[rig.indices[2]])
        np.testing.assert_allclose(run(Parameters()), direct)

    def test_score_ignores_initial_state_and_inactive_joints(self):
        q = np.zeros((3, 12))
        q[1:, 2] = 1
        q[1:, 1] = 2
        trials = [Trial(np.zeros((2, 12)), q, np.zeros_like(q), (2,))]
        score = Replay(fixture(), trials).score(Parameters())
        self.assertEqual(score, dict(q_rmse_rad=1., dq_rmse_rad_s=0., joint_samples=2))

    def test_csv_validation(self):
        rig = fixture()
        x = np.zeros((5, 12))
        trial = Trial(x[:-1], x, x)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"trace.csv"
            save_trial(path, rig.names, trial)
            np.testing.assert_array_equal(read_trial(path, rig.names).q, x)
            with self.assertRaisesRegex(ValueError, "distinct"):
                datasets(rig, path, path)
            lines = path.read_text().splitlines()
            path.write_text("\n".join(lines[:2]+lines[3:]))
            with self.assertRaisesRegex(ValueError, "timestamps"):
                read_trial(path, rig.names)
            with self.assertRaisesRegex(ValueError, "named joint"):
                read_trial(path, ["missing"]*12)

    def test_invalid_parameters(self):
        for kwargs in [dict(delay_ticks=16), dict(friction_nm=(0., 0., np.nan)),
                       dict(damping_nms=(-1., 0., 0.))]:
            with self.assertRaises(ValueError):
                Parameters(**kwargs)

    @unittest.skipUnless(find_spec("cmaes"), "requires requirements-sysid.txt")
    def test_fit_reproducible_on_same_training_data(self):
        rig = fixture()
        x = np.zeros((40, 12))
        x[4:] = .1
        q, dq = rig.simulate(Parameters(delay_ticks=4), filtered(x, 1.), x[0], x[0])
        batch = Replay(rig, [Trial(x, q, dq)])
        a, info = fit(batch, 2, 3)
        b, _ = fit(batch, 2, 3)
        self.assertEqual(a, b)
        self.assertLessEqual(batch.score(a)["q_rmse_rad"], info["best_train_rmse_rad"][0])

    def test_fixed_base_no_contacts(self):
        for robot in ("ffr_aegis_ultra", "go2", "l2f"):
            if not load(robot).urdf.is_file():
                self.skipTest("download public models first")
            rig, _ = build_rig(robot, False)
            home = np.tile(load(robot).home, 4)
            x = np.tile(home, (20, 1))
            _, dq = rig.simulate(Parameters(), filtered(x, rig.alpha), home, np.zeros(12))
            self.assertLess(np.max(np.abs(dq)), 2.)
