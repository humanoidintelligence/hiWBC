"""``microduck_loco`` on Pollen Robotics' Microduck: the policies the robot ships with.

ONNX from ``pollen-robotics/microduck-policies`` on the Hugging Face Hub (Apache-2.0):
download them into ``checkpoint_dir`` (default ``~/.cache/hiwbc/microduck``, or set
``HIWBC_MICRODUCK_MODELS``). Joint names and home pose from ``pollen-robotics/microduck``
(``duck-ipc-proto`` ``JOINT_NAMES``, ``duck-control/src/model.rs`` ``DEFAULT_POSITION``);
the mouth is not a policy joint, WbcRobot holds it. Gains are the robot's (servo firmware
``position_p_gain`` 200 on hardware, the MJCF's kp 0.55 in MuJoCo), so none are sent.
Variants:

* ``default``: ``velstand.onnx``, walking that also stands at zero command and gets up
  after a fall; the robot's default walk policy.
* ``walking``: ``alpha_walking.onnx``, walking only.
* ``stand``: ``alpha_stand.onnx``, standing only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ...controllers.microduck_loco import MicroduckLocoController
from ...registry import register_profile
from ...runtime import load_onnx_runner
from .._common import checkpoint

MICRODUCK_MODELS = os.environ.get("HIWBC_MICRODUCK_MODELS", "~/.cache/hiwbc/microduck")

JOINT_NAMES = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)  # fmt: skip

DEFAULT_POS = (
    0.0, -0.0873, -0.4579, -0.0049, 0.4530,
    0.3491, 0.3491, 0.0, 0.0,
    0.0, 0.0873, 0.4579, 0.0049, -0.4530,
)  # fmt: skip


@dataclass(frozen=True)
class Variant:
    checkpoint: str
    velocity_limits: tuple | None = None
    #: ``profile_info()["locomotion"]``: measured start hints (None: not measured).
    locomotion: dict | None = None


# From standstill (stand 1 s, one axis 6 s on pollen_microduck_mujoco): vx steps off at
# 0.3 forward and 0.35 backward, wz turns in place from 1.0 (-) / 1.2 (+) at about 0.45 of
# the command, vy never reaches 0.3 of the command (at most ~0.1 m/s at 0.8) (2026-12-18).
VELSTAND = Variant("velstand.onnx",
                   locomotion={"start_speed": {"vx": 0.35, "wz": 1.2}, "turn_in_place": True})
WALKING = Variant("alpha_walking.onnx")
STAND = Variant("alpha_stand.onnx")


def info(v: Variant, options: dict) -> dict:
    return {"joint_names": JOINT_NAMES, "velocity_limits": v.velocity_limits,
            "locomotion": v.locomotion, "files": [Path(options["checkpoint_dir"]).expanduser() / v.checkpoint]}


def build(v: Variant, options: dict) -> MicroduckLocoController:
    fn = load_onnx_runner(str(checkpoint(options["checkpoint_dir"], v.checkpoint)))
    return MicroduckLocoController(
        default_pos=DEFAULT_POS, forward_fn=fn, joint_names=JOINT_NAMES,
        velocity_limits=v.velocity_limits)


register_profile(
    "microduck_loco/pollen_microduck",
    build=build,
    variants={"default": VELSTAND, "walking": WALKING, "stand": STAND},
    default_options={"checkpoint_dir": MICRODUCK_MODELS},
    description="Pollen Robotics' Microduck walk / stand ONNX (microduck-policies)",
    info=info,
)
