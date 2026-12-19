"""Robot catalogue: one YAML per robot in ``configs/robots``.

Every robot is built into the same canonical MJCF (``build_asset.py``), so nothing after the
build depends on the vendor's naming:

    root body   trunk
    legs        FL FR RL RR (this is also the joint order)
    joints      <LEG>_hip_joint (abduction, +x), <LEG>_thigh_joint (+y), <LEG>_calf_joint (+y)
    bodies      <LEG>_hip, <LEG>_thigh, <LEG>_calf
    foot        site <LEG>, sphere geom <LEG>_foot_collision
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "robots"
ASSET_DIR = ROOT / "assets" / "robots"

LEGS = ("FL", "FR", "RL", "RR")
PARTS = ("hip", "thigh", "calf")
MIRROR_LEG = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}
ROOT_BODY = "trunk"
JOINT_NAMES = tuple(f"{leg}_{part}_joint" for leg in LEGS for part in PARTS)
FOOT_GEOM_REGEX = r"^(FL|FR|RL|RR)_foot_collision$"
COLLISION_REGEX = r".*_collision$"


@dataclass(frozen=True)
class RobotCfg:
    name: str
    display_name: str
    urdf: Path
    mesh_dir: Path
    base_link: str
    legs: dict[str, tuple[str, str, str, str]]  # leg -> vendor (abad joint, thigh joint, calf joint, foot link)
    foot_radius: float
    trunk_box: tuple[tuple[float, float, float], tuple[float, float, float]]  # half extents, position
    home: tuple[float, float, float]  # abad, thigh, calf (rad), all legs
    kp: float
    kd: float
    effort: tuple[float, float, float]  # abad, thigh, calf (N m)
    action_scale: float
    armature: tuple[float, float, float]
    frictionloss: tuple[float, float, float]
    joint_range: dict[str, tuple[float, float]]  # optional narrowing per part (e.g. the runner's send window)
    delay_substeps: tuple[int, int]  # command delay in physics substeps, drawn per episode
    notes: dict

    @property
    def xml(self) -> Path:
        return ASSET_DIR / self.name / f"{self.name}.xml"

    @property
    def home_dict(self) -> dict[str, float]:
        return {f"{leg}_{part}_joint": self.home[k] for leg in LEGS for k, part in enumerate(PARTS)}

    @property
    def vendor_joint_names(self) -> tuple[str, ...]:
        """Vendor joint names in the canonical order (for exporting a policy to the robot's runner)."""
        return tuple(self.legs[leg][k] for leg in LEGS for k in range(3))


def robot_names() -> tuple[str, ...]:
    return tuple(sorted(p.stem for p in CONFIG_DIR.glob("*.yaml")))


def load(name: str) -> RobotCfg:
    path = CONFIG_DIR / f"{name}.yaml"
    raw = yaml.safe_load(path.read_text())
    urdf = (ROOT / raw["source"]["urdf"]).resolve()
    act = raw["actuator"]

    def triple(value) -> tuple[float, float, float]:
        return tuple(float(v) for v in value) if isinstance(value, (list, tuple)) else (float(value),) * 3

    box = raw["trunk_box"]
    return RobotCfg(
        name=name,
        display_name=raw["display_name"],
        urdf=urdf,
        mesh_dir=(urdf.parent / raw["source"].get("mesh_dir", ".")).resolve(),
        base_link=raw["base_link"],
        legs={leg: tuple(raw["legs"][leg]) for leg in LEGS},
        foot_radius=float(raw["foot_radius"]),
        trunk_box=(tuple(map(float, box["half"])), tuple(map(float, box.get("pos", (0, 0, 0))))),
        home=tuple(map(float, raw["home"])),
        kp=float(act["kp"]),
        kd=float(act["kd"]),
        effort=triple(act["effort"]),
        action_scale=float(act.get("action_scale", 0.25)),
        armature=triple(act.get("armature", 0.0)),
        frictionloss=triple(act.get("frictionloss", 0.0)),
        joint_range={k: tuple(map(float, v)) for k, v in (raw.get("joint_range") or {}).items()},
        delay_substeps=tuple(int(v) for v in raw.get("delay_substeps", (0, 0))),
        notes=raw.get("notes") or {},
    )
