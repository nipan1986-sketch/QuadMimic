import json
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from quadmimic import train, world
from quadmimic.catalog import load
from quadmimic.pd_baseline import build


class BackendTests(unittest.TestCase):
    def test_backend_flags(self):
        for backend, module in (("ppo", "m6_train"), ("supermimic", "world")):
            with patch(f"quadmimic.{module}.main") as run:
                train.main(["--backend", backend, "--seed", "21", "--run", "check"])
                run.assert_called_once_with(["--seed", "21", "--run", "check"])

    def test_wheels_are_not_point_feet(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            train.main(["--backend", "supermimic", "--robot", "l2_ultra"])

    def test_convert_and_lock(self):
        name = "go2"
        model, digest = build(load(name))
        names = [model.joint(i).name for i in range(1, model.njnt)]
        clips = (("train", "constant0", None), ("holdout", "route", None))
        with (
            TemporaryDirectory() as tmp,
            patch.object(world, "SKILLS", Path(tmp) / "skills"),
            patch.object(world, "WORLD", Path(tmp) / "world"),
            patch.object(world, "clips", return_value=clips),
        ):
            src = world.SKILLS / name
            for idx, (split, key, _) in enumerate(clips):
                (src / split).mkdir(parents=True)
                q = np.tile(model.qpos0, (50, 1))
                q[:, 2] = 0.34
                q[:, 7:] = world.HOME
                q[:, 0] = idx * 0.1
                np.savez(src / split / f"{key}.npz", names=names, qpos=q, qvel=np.zeros((50, 18)))
            (src / "manifest.json").write_text(json.dumps({"urdf": digest}))
            (src / "actor.onnx").write_bytes(b"test")
            world.prepare(name)
            world.verify(name, evaluation=True)
            folder = world.WORLD / name
            self.assertEqual([p.name for p in (folder / "train").glob("*.npz")], ["constant0.npz"])
            with self.assertRaises(FileExistsError):
                world.prepare(name)
            (src / "holdout/route.npz").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "source changed"):
                world.verify(name, evaluation=True)
            (src / "actor.onnx").write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "baseline changed"):
                world.verify(name)
