"""Velocity-command locomotion for Mondo Robotics' Beni (two-wheeled, legged).

Replicates the 40-D observation of ``Mondo-Robotics/Open-Beni``
(``python/beni_rl/beni_velocity_flat_env_cfg.py`` ``POLICY_OBSERVATION_LAYOUT``;
the browser runtime ``web/game/physics.mjs`` ``observation()`` builds the same),
which its ``assets/models/policy.onnx`` is exported against (GRU-512:
``obs[1,40], h_in[1,1,512] -> actions[1,7], h_out``; 100 Hz: training steps
MuJoCo at 0.002 s with decimation 5):

    index   width  contents
    0..3        3  body gyro (imu_site, body frame), rad/s
    3..6        3  projected gravity, body frame
    6..9        3  command vx, 0, wz
    9..14       5  joint position minus default: L1 R1 head_yaw L2 R2
    14..21      7  joint velocity: L1 R1 head_yaw L2 R2 LW RW
    21..28      7  previous action (raw policy output)
    28..31      3  body pose command: pitch, roll (rad), height (m)
    31..33      2  gimbal command: yaw (rad), enable
    33..36      3  head gyro, rad/s
    36..40      4  jump command (flag, phase, height, distance); all 0, no jump

Actions, in order ``L1 R1 L2 R2 LW RW head_yaw``: hips and knees are position
targets ``default + 0.25 a``, head_yaw ``0.5 a``, and the wheels velocity targets
``20 a`` rad/s under ``kp = 0`` (``JointTarget.velocity``). The command is ramped
toward the reference by at most 0.03 m/s (vx) and 0.06 rad/s (wz) per tick, as the
browser runtime does to keep the robot inside its trained envelope.
Field order is safety-critical and matches the Open-Beni source exactly.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ..controller import Controller
from ..math_utils import gravity_orientation
from ..registry import register_controller
from ..types import ControllerState, JointTarget, Reference, ReferenceKind

OBS_LEN = 40
NUM_ACTIONS = 7
#: Index of each observed joint (``obs_joint_names`` order L1 R1 head_yaw L2 R2 LW RW)
#: for each action (``joint_names`` order L1 R1 L2 R2 LW RW head_yaw).
OBS_OF_ACTION = (0, 1, 3, 4, 5, 6, 2)
WHEELS = (4, 5)                                         # LW, RW in action order
ACTION_SCALE = (0.25, 0.25, 0.25, 0.25, 20.0, 20.0, 0.5)
VX_STEP, WZ_STEP = 0.03, 0.06                           # physics.mjs step()
#: Trained ranges (beni_velocity_flat_env_cfg.py): pitch, roll rad; height m.
BODY_POSE_RANGE = ((-0.1, 0.1), (-0.1, 0.1), (0.10, 0.12))
BODY_POSE_DEFAULT = (0.0, 0.0, 0.11)


class BeniLocoController(Controller):
    """Beni balance-and-drive policy over the 40-D observation.

    The VELOCITY reference is ``[vx, vy, wz]``; Beni cannot strafe, so ``vy`` is
    ignored. Optional ``reference.extra`` entries: ``body_pose`` (pitch rad, roll
    rad, height m; default ``[0, 0, 0.11]``, clipped to the trained range) and
    ``head_yaw`` (gimbal yaw, rad, default 0). The head gyro is read from
    ``state.extra[head_gyro_key]``.
    """

    accepts = (ReferenceKind.VELOCITY,)
    sends_joint_velocity = True

    def __init__(
        self,
        *,
        default_pos: Sequence[float],
        forward_fn: Callable,
        head_gyro_key: str = "head_angular_velocity",
        control_hz: int = 100,
        **base,
    ) -> None:
        super().__init__(
            num_actions=NUM_ACTIONS,
            default_pos=default_pos,
            action_scale=ACTION_SCALE,
            control_dt=1.0 / control_hz,
            **{"stand_command": (0.0, 0.0, 0.0), **base},
        )
        if any(self.default_pos[i] != 0.0 for i in WHEELS):
            raise ValueError("default_pos of the wheels must be 0 (they are velocity-driven)")
        if self.kp is not None and any(self.kp[i] != 0.0 for i in WHEELS):
            raise ValueError("kp of the wheels must be 0 (they are velocity-driven)")
        self._forward_fn = forward_fn
        self.head_gyro_key = head_gyro_key
        self._command = np.zeros(2, dtype=np.float32)   # ramped vx, wz

    def reset(self) -> None:
        super().reset()
        self._command = np.zeros(2, dtype=np.float32)

    def _ramp(self, reference: Reference) -> np.ndarray:
        if reference.value is None:
            raise ValueError("VELOCITY reference requires a [vx, vy, wz] command in value")
        v = np.asarray(reference.value, dtype=np.float32).reshape(-1)
        if v.shape != (3,):
            raise ValueError(f"velocity command has shape {v.shape}, expected (3,)")
        step = np.array([VX_STEP, WZ_STEP], dtype=np.float32)
        self._command = self._command + np.clip(v[[0, 2]] - self._command, -step, step)
        return self._command

    @staticmethod
    def pose_block(reference: Reference) -> np.ndarray:
        """Body pose (pitch, roll, height) and gimbal (yaw, enable): slots 28..33."""
        pose = np.asarray(reference.extra.get("body_pose", BODY_POSE_DEFAULT), np.float32).reshape(-1)
        if pose.shape != (3,):
            raise ValueError(f"body_pose has shape {pose.shape}, expected (3,)")
        lo, hi = np.asarray(BODY_POSE_RANGE, np.float32).T
        yaw = float(reference.extra.get("head_yaw", 0.0))
        return np.concatenate([np.clip(pose, lo, hi), [yaw, 1.0]]).astype(np.float32)

    def observe(self, state: ControllerState, reference: Reference) -> np.ndarray:
        if self.head_gyro_key not in state.extra:
            raise ValueError(f"state.extra has no {self.head_gyro_key!r} (the head gyro)")
        head_gyro = np.asarray(state.extra[self.head_gyro_key], np.float32).reshape(-1)
        if head_gyro.shape != (3,):
            raise ValueError(f"{self.head_gyro_key} has shape {head_gyro.shape}, expected (3,)")
        vx, wz = self._ramp(reference)
        default_obs = np.empty(NUM_ACTIONS, np.float32)
        default_obs[list(OBS_OF_ACTION)] = self.default_pos
        obs = np.concatenate([
            state.base_ang_vel,
            gravity_orientation(state.base_quat),
            [vx, 0.0, wz],
            (state.dof_pos - default_obs)[:5],
            state.dof_vel,
            self._last_action,
            self.pose_block(reference),
            head_gyro,
            np.zeros(4),
        ]).astype(np.float32)
        if obs.shape != (OBS_LEN,):
            raise ValueError(f"observation has shape {obs.shape}, expected ({OBS_LEN},)")
        return obs

    def forward(self, obs: np.ndarray) -> np.ndarray:
        return self._forward_fn(obs)

    def step(self, state: ControllerState, reference: Reference) -> JointTarget:
        target = super().step(state, reference)
        position = target.position.copy()
        velocity = np.zeros(NUM_ACTIONS, dtype=np.float32)
        for i in WHEELS:
            velocity[i] = position[i]                    # 20 a: default 0 + scaled action
            # kp is 0 on a wheel; aim at where it is so no position error shows up.
            position[i] = state.dof_pos[OBS_OF_ACTION[i]]
        return JointTarget(position=position, kp=target.kp, kd=target.kd, velocity=velocity)


@register_controller("beni_loco")
def _build_beni(**kwargs) -> BeniLocoController:
    return BeniLocoController(**kwargs)
