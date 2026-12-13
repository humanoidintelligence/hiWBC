"""``supermimic`` on the 29-DoF Unitree G1, from a supermimic_deploy ``assets/`` bundle.

Unofficial. Default pose, action scale, gains, effort limits and the control
period come from the bundle's ``config.json``; its joint order must be
:data:`SUPERMIMIC_JOINT_NAMES` and ``policy.onnx`` must match its sha256.
See docs/guides/motion_tracking.md.
"""

from __future__ import annotations

from ...controllers.supermimic import SuperMimicController
from ...registry import register_profile
from .._common import files_info

#: Joint order of the G1 policy, hiRobot's names: the Unitree SDK / MuJoCo order
#: (the bundle's ``config.json`` keeps the ``_joint`` suffix).
SUPERMIMIC_JOINT_NAMES = (
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw",
    "left_knee", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw",
    "right_knee", "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw",
    "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw",
    "right_elbow", "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
)


def build(_variant, options: dict) -> SuperMimicController:
    ctrl = SuperMimicController.from_bundle(
        options["checkpoint_dir"], joint_names=SUPERMIMIC_JOINT_NAMES,
        check_hash=options["check_hash"], providers=options["providers"],
        bound_torque=options["bound_torque"])
    ctrl.reset()
    return ctrl


register_profile(
    "supermimic/unitree_g1",
    build=build,
    variants={"default": None},
    default_options={"checkpoint_dir": "~/.cache/hiwbc/supermimic/assets", "check_hash": True,
                     "providers": None, "bound_torque": True},
    description="SuperMimic tracker on the 29-DoF G1 (unofficial bundle)",
    info=lambda _v, o: files_info(o["checkpoint_dir"], "config.json", "policy.onnx"),
)
