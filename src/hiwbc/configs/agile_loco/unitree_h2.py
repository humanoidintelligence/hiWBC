"""``agile_loco`` on the Unitree H2 (31 joints): NVIDIA's released WBC-AGILE policy.

The bundle is ``nvidia/agile_wbc_unitree_h2`` on the Hugging Face Hub (NVIDIA Open
Model License, revision ``222da1d``): ``agile_velocity.onnx``, ``agile_velocity.yaml``
and ``agile_velocity_initial_values.safetensors``, exported from WBC-AGILE's
``Velocity-H2-History-v0`` (``agile/rl_env/tasks/locomotion/h2/``). Put the three
files in ``checkpoint_dir`` (default ``~/.cache/hiwbc/agile``, or set
``HIWBC_AGILE_MODELS``); ``python -m hiwbc.setup agile_loco/unitree_h2`` fetches them.

Everything the controller needs is read from the YAML and checked at load
(:func:`~hiwbc.controllers.agile_loco.read_bundle`): the inputs, the 31 state joints
and the 14 driven ones (legs, waist roll and pitch), the 50 Hz rate, the history
feedback and its initial values, and the default pose and gains. Joint names are
the YAML's without ``_joint``, which are hiRobot's ``body/unitree/h2`` names. This
module only checks them against :data:`H2_JOINT_NAMES`.

The other 17 joints (waist yaw, arms, head) are not driven: ``WbcRobot`` holds them
as direct joints (``direct_kp`` / ``direct_kd``; ``configs/robots/
unitree_h2_agile_loco.yaml``).

``velocity_limits``: the trained command ranges (WBC-AGILE's G1 velocity-history
``CommandsCfg``, which the H2 task inherits): vx and vy +-0.5 m/s, wz +-1.0 rad/s.
"""

from __future__ import annotations

import os

from ...controllers.agile_loco import AgileLocoController, load_bundle_runner, read_bundle
from ...controllers.agile_loco.bundle import BundleError
from ...registry import register_profile
from .._common import checkpoint, files_info, strip_joint

AGILE_MODELS = os.environ.get("HIWBC_AGILE_MODELS", "~/.cache/hiwbc/agile")
FILES = ("agile_velocity.yaml", "agile_velocity.onnx",
         "agile_velocity_initial_values.safetensors")

#: hiRobot's H2 joints (body/unitree/h2.yaml, the SDK's JointIndex order).
H2_JOINT_NAMES = (
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee",
    "left_ankle_roll", "left_ankle_pitch",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee",
    "right_ankle_roll", "right_ankle_pitch",
    "waist_roll", "waist_pitch", "waist_yaw",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "left_wrist_yaw", "left_wrist_pitch", "left_wrist_roll",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
    "right_wrist_yaw", "right_wrist_pitch", "right_wrist_roll",
    "head_pitch", "head_yaw",
)
#: Trained command ranges (vx, vy, wz).
VELOCITY_LIMITS = ((-0.5, 0.5), (-0.5, 0.5), (-1.0, 1.0))
CONTROL_HZ = 50.0
#: ``profile_info()["locomotion"]``: from standstill (stand 1 s, one axis 6 s on
#: unitree_h2_mujoco), the larger of the two directions; wz turns from 0.2 (2026-12-18).
LOCOMOTION = {"start_speed": {"vx": 0.35, "vy": 0.25, "wz": 0.2}, "turn_in_place": True}

VARIANTS = {"default": {"yaml": "agile_velocity.yaml"}}


def build(v: dict, options: dict) -> AgileLocoController:
    for f in FILES:
        checkpoint(options["checkpoint_dir"], f)
    bundle = read_bundle(checkpoint(options["checkpoint_dir"], v["yaml"]), frequency=CONTROL_HZ)
    state = strip_joint(bundle.state_joints)
    if sorted(state) != sorted(H2_JOINT_NAMES):
        raise BundleError(f"the bundle's joints {list(state)} are not the H2's 31 joints")
    driven = strip_joint(bundle.action_joints)
    missing = [j for j in bundle.action_joints if j not in bundle.defaults]
    if missing:
        raise BundleError(f"the bundle has no default pose / gains for {missing}")
    pos, kp, kd = zip(*(bundle.defaults[j] for j in bundle.action_joints))
    return AgileLocoController(
        default_pos=pos, kp=kp, kd=kd, joint_names=driven, obs_joint_names=state,
        forward_fn=load_bundle_runner(bundle, providers=options["providers"]),
        control_hz=bundle.frequency, velocity_limits=VELOCITY_LIMITS)


register_profile(
    "agile_loco/unitree_h2",
    build=build,
    variants=VARIANTS,
    default_options={"checkpoint_dir": AGILE_MODELS, "providers": None},
    description="NVIDIA's WBC-AGILE H2 velocity policy (LEAPP bundle, nvidia/agile_wbc_unitree_h2)",
    info=lambda v, o: {**files_info(o["checkpoint_dir"], *FILES),
                       "velocity_limits": VELOCITY_LIMITS, "locomotion": LOCOMOTION},
)
