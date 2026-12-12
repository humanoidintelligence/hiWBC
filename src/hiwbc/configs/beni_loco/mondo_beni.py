"""``beni_loco`` on Mondo Robotics' Beni: the policy Open-Beni ships with.

ONNX from ``Mondo-Robotics/Open-Beni`` (MIT, ``assets/models/policy.onnx``, read at
commit ``4545b86``): copy it into ``checkpoint_dir`` (default ``~/.cache/hiwbc/beni``,
or set ``HIWBC_BENI_MODELS``). Joint names, default pose and motor gains from
``python/beni_rl/beni_robot.py`` (the training values, not the MJCF's actuators);
joint names are the MJCF's. ``head_roll_joint`` is not a policy joint: training held
it with kp 2, kd 0, so WbcRobot holds it as a direct joint (configure
``direct_kp: [2.0]``, ``direct_kd: [0.0]``).

Variants:

* ``default``: ``policy.onnx``.
* ``best``: ``policy_best.onnx``, the repository's best-checkpoint export.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ...controllers.beni import BeniLocoController
from ...registry import register_profile
from ...runtime import load_onnx_runner
from .._common import checkpoint

BENI_MODELS = os.environ.get("HIWBC_BENI_MODELS", "~/.cache/hiwbc/beni")

#: Action order (beni_robot.py BENI_ACTION_ORDER).
JOINT_NAMES = ("L1", "R1", "L2", "R2", "LW", "RW", "head_yaw_joint")
#: Observation order (POLICY_OBSERVATION_LAYOUT joint_pos / joint_vel).
OBS_JOINT_NAMES = ("L1", "R1", "head_yaw_joint", "L2", "R2", "LW", "RW")
#: Hips 0.3, knees 0.5 rad at encoder zero (MJCF ref set to 0); wheels and head 0.
DEFAULT_POS = (0.3, 0.3, 0.5, 0.5, 0.0, 0.0, 0.0)
KP = (0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 3.0)
KD = (0.02, 0.02, 0.02, 0.02, 0.004, 0.004, 0.05)


@dataclass(frozen=True)
class Variant:
    checkpoint: str
    #: Trained command ranges (beni_velocity_flat_env_cfg.py): vx +-2 m/s, wz +-5 rad/s;
    #: vy is not a Beni command. On hiRobot's mondo_beni_mujoco
    #: both variants held and tracked every endpoint and vx +-1.5 with wz +-3 combined,
    #: 5 s each from standstill; vx 2 with wz 5 held but did not turn, so not advertised.
    velocity_limits: tuple | None = ((-1.5, 1.5), (0.0, 0.0), (-3.0, 3.0))


POLICY = Variant("policy.onnx")
BEST = Variant("policy_best.onnx")


def info(v: Variant, options: dict) -> dict:
    return {"joint_names": JOINT_NAMES, "velocity_limits": v.velocity_limits,
            "files": [Path(options["checkpoint_dir"]).expanduser() / v.checkpoint]}


def build(v: Variant, options: dict) -> BeniLocoController:
    fn = load_onnx_runner(str(checkpoint(options["checkpoint_dir"], v.checkpoint)),
                          state={"h_in": "h_out"}, num_threads=1)
    return BeniLocoController(
        default_pos=DEFAULT_POS, forward_fn=fn, joint_names=JOINT_NAMES,
        obs_joint_names=OBS_JOINT_NAMES, kp=KP, kd=KD,
        head_gyro_key=options["head_gyro_key"], velocity_limits=v.velocity_limits)


register_profile(
    "beni_loco/mondo_beni",
    build=build,
    variants={"default": POLICY, "best": BEST},
    default_options={"checkpoint_dir": BENI_MODELS, "head_gyro_key": "head_angular_velocity"},
    description="Mondo Robotics' Beni balance-and-drive GRU ONNX (Open-Beni)",
    info=info,
)
