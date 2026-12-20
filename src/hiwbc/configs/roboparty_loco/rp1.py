"""``roboparty_loco`` on RoboParty's RP1 (28 DoF): the walking ONNX it ships.

From ``Roboparty/roboparty_inference`` ``robots/rp1`` (see ``_common.py`` for where the
files go). ``configs/default.yaml`` ``usd2urdf`` is the identity, so the URDF order is
the policy order: ``Roboparty/robolab`` ``robolab/assets/robots/roboparty.py``
``RP1_JOINT_ORDER``. Variants, both 3 frames term-major with the same pose and gains:

* ``default``: ``rp1/policy.onnx`` (``configs/default.yaml``), flat ground.
* ``rough``: ``rp1/policy_rough.onnx`` (``configs/rough.yaml``), trained on rough terrain.

Not supported: RP1 24 DoF (``robots/rp1_24dof``). Its runtime low-pass filters the PD
target at 500 Hz (``act_alpha: 0.33``, ``dt: 0.002``), which a 50 Hz controller cannot
reproduce.
"""

from __future__ import annotations

from ...registry import register_profile
from .._common import strip_joint
from ._common import ROBOPARTY_MODELS, Variant, build, info

JOINT_NAMES = strip_joint((
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_roll_joint", "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_yaw_joint", "left_wrist_pitch_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_yaw_joint", "right_wrist_pitch_joint",
))  # fmt: skip
USD2URDF = tuple(range(28))
#: configs/default.yaml:25-42 (same in rough.yaml). Left/right knees and elbows have
#: opposite signs: the two sides' joint axes are mirrored in the RP1 URDF.
URDF_DEFAULT = (
    -0.1, 0.0, 0.0, -0.3, -0.2, 0.0,
    0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    0.0, 0.0,
    0.2, 0.2, 0.0, -1.2, 0.0, 0.0, 0.0,
    -0.2, -0.2, 0.0, 1.2, 0.0, 0.0, 0.0,
)  # fmt: skip
URDF_KP = (
    120.0, 120.0, 35.0, 120.0, 25.0, 25.0,
    120.0, 120.0, 35.0, 120.0, 25.0, 25.0,
    120.0, 120.0,
    35.0, 12.5, 12.5, 12.5, 12.5, 12.5, 12.5,
    35.0, 12.5, 12.5, 12.5, 12.5, 12.5, 12.5,
)  # fmt: skip
URDF_KD = (
    7.5, 7.5, 2.5, 7.5, 1.5, 1.5,
    7.5, 7.5, 2.5, 7.5, 1.5, 1.5,
    7.5, 7.5,
    2.5, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75,
    2.5, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75,
)  # fmt: skip

_RP1 = {"joint_names": JOINT_NAMES, "usd2urdf": USD2URDF, "urdf_default": URDF_DEFAULT,
        "urdf_kp": URDF_KP, "urdf_kd": URDF_KD, "frame_stack": 3, "stack_order": "term_major",
        "command_clip": ((-0.4, 0.6), (-0.4, 0.4), (-0.8, 0.8)),
        # Each value held 5 s from standstill on hiRobot's roboparty_rp1_mujoco without
        # falling, both variants (2026-12-11).
        # Forward from standstill `default` waits ~2.5 s at vx 0.3 before its first step
        # (1.1 s at 0.35, 0.5 s at 0.5) and does not step below 0.3; the policy's own
        # threshold (2026-12-12).
        "velocity_limits": ((-0.3, 0.5), (-0.3, 0.3), (-0.8, 0.8))}
# From standstill (stand 1 s, one axis 6 s), the larger of the two directions (2026-12-18).
DEFAULT = Variant("rp1/policy.onnx", **_RP1,
                  locomotion={"start_speed": {"vx": 0.3, "vy": 0.25, "wz": 0.4},
                              "turn_in_place": True})
ROUGH = Variant("rp1/policy_rough.onnx", **_RP1)

register_profile(
    "roboparty_loco/rp1",
    build=build,
    variants={"default": DEFAULT, "rough": ROUGH},
    default_options={"checkpoint_dir": ROBOPARTY_MODELS},
    description="RoboParty RP1 (28 DoF) walking ONNX (roboparty_inference)",
    info=info,
)
