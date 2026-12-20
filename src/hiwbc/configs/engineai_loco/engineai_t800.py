"""``engineai_loco`` on the EngineAI T800: the AMP walk policies.

ONNX exported by ``engineai-robotics/engineai_rl_lab`` (BSD-3-Clause, commit ``c53f7ec``,
task ``AMP-Flat-T800-v1``); copy into ``checkpoint_dir`` (default ``~/.cache/hiwbc/engineai``,
or set ``HIWBC_ENGINEAI_MODELS``). Variants:

* ``default``: ``t800_amp_walk.onnx`` <- ``logs/rsl_rl/amp_velocity_flat_t800/
  2026-09-18_12-15-11/export/model_19999.onnx`` (rough ±2 cm terrain, mirror loss).
* ``plane``: ``t800_amp_walk_plane.onnx`` <- ``.../2026-09-14_20-18-10/export/
  model_19999.onnx`` (flat plane, no symmetry loss).

The native SDK (``6065bb2``) ships no ``rl_lab`` config for the T800 (its T800 walker is the
older 22-joint ``rl_walking_example``), so the values are the training ones:
``engineai_rl_lab`` ``robots/t800.py`` (default pose, gains, ``T800_ACTION_SCALE``). They run
through the same ``RlLabRunner`` layout as the PM01. The leg / arm gains equal the SDK's
``assets/config/t800/rl_walking_example/default.yaml``. Joint names are the SDK's and the
MJCF's. ``J23_HEAD_PITCH`` / ``J24_HEAD_YAW`` are not policy joints; training held them
at 0 with kp 100, kd 1 (configure ``direct_kp: [100.0, 100.0]``, ``direct_kd: [1.0, 1.0]``).
"""

from __future__ import annotations

from ...registry import register_profile
from ._common import ENGINEAI_MODELS, Robot, Variant, build, info

#: Policy joint order (t800.py T800_DFS_JOINT_NAMES).
JOINT_NAMES = (
    "J00_HIP_PITCH_L", "J01_HIP_ROLL_L", "J02_HIP_YAW_L", "J03_KNEE_PITCH_L",
    "J04_ANKLE_PITCH_L", "J05_ANKLE_ROLL_L",
    "J06_HIP_PITCH_R", "J07_HIP_ROLL_R", "J08_HIP_YAW_R", "J09_KNEE_PITCH_R",
    "J10_ANKLE_PITCH_R", "J11_ANKLE_ROLL_R",
    "J12_TORSO_YAW",
    "J13_SHOULDER_PITCH_L", "J14_SHOULDER_ROLL_L", "J15_SHOULDER_YAW_L",
    "J16_ELBOW_PITCH_L", "J17_ELBOW_YAW_L",
    "J18_SHOULDER_PITCH_R", "J19_SHOULDER_ROLL_R", "J20_SHOULDER_YAW_R",
    "J21_ELBOW_PITCH_R", "J22_ELBOW_YAW_R",
)  # fmt: skip

_LEG_Q = (-0.06, 0.0, 0.0, 0.12, -0.06, 0.0)
_LEG_SCALE = (0.5, 0.2, 0.2, 0.5, 0.5, 0.2)
_LEG_KP = (180.0, 100.0, 100.0, 180.0, 40.0, 40.0)
_LEG_KD = (5.0, 3.0, 3.0, 5.0, 0.3, 0.3)
_ARM_SCALE = (0.2, 0.2, 0.05, 0.2, 0.05)
_ARM_KP = (60.0, 50.0, 50.0, 60.0, 50.0)

T800 = Robot(
    joint_names=JOINT_NAMES,
    default_pos=_LEG_Q * 2 + (0.0,) + (0.0, 0.15, 0.0, -0.25, 0.0) + (0.0, -0.15, 0.0, -0.25, 0.0),
    action_scale=_LEG_SCALE * 2 + (0.2,) + _ARM_SCALE * 2,
    kp=_LEG_KP * 2 + (100.0,) + _ARM_KP * 2,
    kd=_LEG_KD * 2 + (5.0,) + (0.3,) * 10,
)

#: The head joints the policy does not drive, and how training held them.
DIRECT_JOINTS = {"J23_HEAD_PITCH": {"kp": 100.0, "kd": 1.0},
                 "J24_HEAD_YAW": {"kp": 100.0, "kd": 1.0}}

# locomotion: from standstill (stand 1 s, then one axis 6 s on engineai_t800_mujoco) vx
# steps off from 0.25; wz alone up to 0.8 only twitches (2026-12-18).
AMP_WALK = Variant("t800_amp_walk.onnx",
                   locomotion={"start_speed": {"vx": 0.25}, "turn_in_place": False})
#: Not run through hiRobot yet, so no velocity limits advertised.
AMP_WALK_PLANE = Variant("t800_amp_walk_plane.onnx", velocity_limits=None)

register_profile(
    "engineai_loco/engineai_t800",
    build=lambda v, options: build(T800, v, options),
    variants={"default": AMP_WALK, "plane": AMP_WALK_PLANE},
    default_options={"checkpoint_dir": ENGINEAI_MODELS},
    description="EngineAI T800 AMP walk ONNX (engineai_rl_lab)",
    info=lambda v, options: info(T800, v, options),
)
