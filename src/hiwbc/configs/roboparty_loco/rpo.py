"""``roboparty_loco`` on RoboParty's Roboto Origin (RPO, 23 DoF): the walking ONNX it ships.

From ``Roboparty/roboparty_inference`` ``robots/rpo`` (see ``_common.py`` for where the
files go). Policy joint order: ``Roboparty/robolab`` ``robolab/assets/robots/roboparty.py``
``RPO_JOINT_ORDER``, which is ``configs/default.yaml`` ``usd2urdf`` applied to the URDF
order (``rpo_description/urdf/rpo.urdf``). The ankles are a closed-chain linkage on the
real robot (``robot.yaml`` ``close_chain_motor_idx``); the policy sees them as serial
``ankle_pitch`` / ``ankle_roll`` joints, as in training. Variants:

* ``default``: ``rpo/policy.onnx`` (``configs/default.yaml``), 10 frames frame-major.
* ``amp``: ``rpo/policy_amp.onnx`` (``configs/amp.yaml``), AMP-trained human-like gait,
  3 frames term-major. Same pose and gains; the command is clipped wider.
"""

from __future__ import annotations

from ...registry import register_profile
from .._common import strip_joint
from ._common import ROBOPARTY_MODELS, Variant, build, info

JOINT_NAMES = strip_joint((
    "left_thigh_yaw_joint", "right_thigh_yaw_joint", "torso_joint",
    "left_thigh_roll_joint", "right_thigh_roll_joint",
    "left_arm_pitch_joint", "right_arm_pitch_joint",
    "left_thigh_pitch_joint", "right_thigh_pitch_joint",
    "left_arm_roll_joint", "right_arm_roll_joint",
    "left_knee_joint", "right_knee_joint",
    "left_arm_yaw_joint", "right_arm_yaw_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_elbow_pitch_joint", "right_elbow_pitch_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
    "left_elbow_yaw_joint", "right_elbow_yaw_joint",
))  # fmt: skip
#: configs/default.yaml:19 usd2urdf (policy index -> URDF index); same in amp.yaml.
USD2URDF = (0, 6, 12, 1, 7, 13, 18, 2, 8, 14, 19, 3, 9, 15, 20, 4, 10, 16, 21, 5, 11, 17, 22)
#: URDF order: left leg (6), right leg (6), torso, left arm (5), right arm (5).
#: configs/default.yaml:24-38 (same in amp.yaml).
URDF_DEFAULT = (
    0.0, 0.0, -0.1, 0.3, -0.2, 0.0,
    0.0, 0.0, -0.1, 0.3, -0.2, 0.0, 0.0,
    0.18, 0.06, 0.0, 0.78, 0.0,
    0.18, -0.06, 0.0, 0.78, 0.0,
)  # fmt: skip
URDF_KP = (
    100.0, 100.0, 100.0, 150.0, 40.0, 40.0,
    100.0, 100.0, 100.0, 150.0, 40.0, 40.0, 150.0,
    40.0, 40.0, 40.0, 30.0, 20.0,
    40.0, 40.0, 40.0, 30.0, 20.0,
)  # fmt: skip
URDF_KD = (
    3.3, 3.3, 3.3, 5.0, 2.0, 2.0,
    3.3, 3.3, 3.3, 5.0, 2.0, 2.0, 5.0,
    2.0, 2.0, 2.0, 1.5, 1.0,
    2.0, 2.0, 2.0, 1.5, 1.0,
)  # fmt: skip

_RPO = {"joint_names": JOINT_NAMES, "usd2urdf": USD2URDF, "urdf_default": URDF_DEFAULT,
        "urdf_kp": URDF_KP, "urdf_kd": URDF_KD}
# velocity_limits: each value held 5 s from standstill on hiRobot's roboparty_rpo_mujoco
# without falling (2026-12-11). AMP does not step
# sideways or backward and turns in place only from about |wz| 1, so its vy is 0 and
# its vx starts at 0; at vx 1.0 it tilted 19 deg, so its vx stops at 0.5.
DEFAULT = Variant("rpo/policy.onnx", **_RPO, frame_stack=10, stack_order="frame_major",
                  command_clip=((-0.4, 0.6), (-0.4, 0.4), (-0.8, 0.8)),
                  velocity_limits=((-0.3, 0.6), (-0.3, 0.3), (-0.8, 0.8)),
                  # From standstill (stand 1 s, one axis 6 s), the larger of the two
                  # directions (2026-12-18).
                  locomotion={"start_speed": {"vx": 0.25, "vy": 0.2, "wz": 0.3},
                              "turn_in_place": True})
AMP = Variant("rpo/policy_amp.onnx", **_RPO, frame_stack=3, stack_order="term_major",
              command_clip=((-0.5, 2.0), (-0.6, 0.6), (-1.57, 1.57)),
              velocity_limits=((0.0, 0.5), (0.0, 0.0), (-1.0, 1.0)))

register_profile(
    "roboparty_loco/rpo",
    build=build,
    variants={"default": DEFAULT, "amp": AMP},
    default_options={"checkpoint_dir": ROBOPARTY_MODELS},
    description="RoboParty Roboto Origin (RPO, 23 DoF) walking ONNX (roboparty_inference)",
    info=info,
)
