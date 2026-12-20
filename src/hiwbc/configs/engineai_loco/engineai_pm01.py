"""``engineai_loco`` on the EngineAI PM01 (``pm01_edu``): the AMP walk policy.

ONNX exported by ``engineai-robotics/engineai_rl_lab`` (BSD-3-Clause, commit ``c53f7ec``,
``logs/rsl_rl/amp_velocity_flat_pm01/2026-09-14_22-46-03/export/model_19999.onnx``, task
``AMP-Flat-PM01-v1``): copy it into ``checkpoint_dir`` as ``pm01_amp_walk.onnx`` (default
``~/.cache/hiwbc/engineai``, or set ``HIWBC_ENGINEAI_MODELS``). The SDK runs the MNN
conversion of this policy family through ``RlLabRunner``.

Values from the deployment config ``engineai_robotics_native_sdk``
``assets/config/pm01_edu/rl_lab/default.yaml`` (commit ``6065bb2``), equal to the
training ones in ``engineai_rl_lab`` ``robots/pm01.py`` / ``config/pm01/flat_amp_env_cfg.py``.
Joint names are the SDK's and the MJCF's. ``J23_HEAD_YAW`` is not a policy joint: the
runner holds it at 0 with kp 50, kd 0.3, so WbcRobot holds it as a direct joint
(configure ``direct_kp: [50.0]``, ``direct_kd: [0.3]``).
"""

from __future__ import annotations

from ...registry import register_profile
from ._common import ENGINEAI_MODELS, Robot, Variant, build, info

#: Policy joint order (rl_lab/default.yaml ``active_joint_names``, pm01.py PM_WAIST_DFS_JOINT_NAMES).
JOINT_NAMES = (
    "J00_HIP_PITCH_L", "J01_HIP_ROLL_L", "J02_HIP_YAW_L", "J03_KNEE_PITCH_L",
    "J04_ANKLE_PITCH_L", "J05_ANKLE_ROLL_L",
    "J06_HIP_PITCH_R", "J07_HIP_ROLL_R", "J08_HIP_YAW_R", "J09_KNEE_PITCH_R",
    "J10_ANKLE_PITCH_R", "J11_ANKLE_ROLL_R",
    "J12_WAIST_YAW",
    "J13_SHOULDER_PITCH_L", "J14_SHOULDER_ROLL_L", "J15_SHOULDER_YAW_L",
    "J16_ELBOW_PITCH_L", "J17_ELBOW_YAW_L",
    "J18_SHOULDER_PITCH_R", "J19_SHOULDER_ROLL_R", "J20_SHOULDER_YAW_R",
    "J21_ELBOW_PITCH_R", "J22_ELBOW_YAW_R",
)  # fmt: skip

_LEG_Q = (-0.06, 0.0, 0.0, 0.12, -0.06, 0.0)
_LEG_SCALE = (0.5, 0.2, 0.2, 0.5, 0.5, 0.2)
_LEG_KP = (110.0, 70.0, 70.0, 110.0, 30.0, 30.0)
_LEG_KD = (5.0, 3.0, 3.0, 5.0, 0.3, 0.3)

PM01 = Robot(
    joint_names=JOINT_NAMES,
    default_pos=_LEG_Q * 2 + (0.0,) + (0.0, 0.15, 0.0, -0.25, 0.0) + (0.0, -0.15, 0.0, -0.25, 0.0),
    action_scale=_LEG_SCALE * 2 + (0.2,) + (0.2,) * 10,
    kp=_LEG_KP * 2 + (50.0,) + (50.0,) * 10,
    kd=_LEG_KD * 2 + (3.0,) + (0.3,) * 10,
)

#: The head joint the policy does not drive, and how the runner holds it.
DIRECT_JOINTS = {"J23_HEAD_YAW": {"kp": 50.0, "kd": 0.3}}

#: From standstill PM01 does not step off below vx 0.3 (0.25: stands for 8 s; 0.3 steps off
#: after 1.2 s at 0.13 m/s; 0.4 after 0.9 s at 0.24 m/s; hiRobot's engineai_pm01_mujoco).
#: The lower bound has margin over 0.3. 0 still means stand.
# locomotion: from standstill (stand 1 s, then one axis 6 s on engineai_pm01_mujoco) vx
# steps off from 0.3; wz alone up to 0.8 only twitches (2026-12-18).
AMP_WALK = Variant("pm01_amp_walk.onnx", velocity_limits=((0.4, 0.8), (0.0, 0.0), (-0.5, 0.5)),
                   locomotion={"start_speed": {"vx": 0.3}, "turn_in_place": False})

register_profile(
    "engineai_loco/engineai_pm01",
    build=lambda v, options: build(PM01, v, options),
    variants={"default": AMP_WALK},
    default_options={"checkpoint_dir": ENGINEAI_MODELS},
    description="EngineAI PM01 AMP walk ONNX (engineai_rl_lab, deployed by the native SDK's rl_lab)",
    info=lambda v, options: info(PM01, v, options),
)
