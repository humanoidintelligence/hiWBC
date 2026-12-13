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

from ...controller import Controller
from ...math_utils import gravity_orientation
from ...registry import register_controller
from ...types import ControllerState, JointTarget, Reference, ReferenceKind

#: Observation and action widths of the Beni GRU policy.
OBS_LEN = 40
NUM_ACTIONS = 7


class BeniLocoController(Controller):
    """Beni balance-and-drive policy over the 40-D observation.

    The VELOCITY reference is ``[vx, vy, wz]``; Beni cannot strafe, so ``vy`` is
    ignored. Optional ``reference.extra`` entries: ``body_pose`` (pitch rad, roll
    rad, height m; default is :attr:`body_pose_default`, clipped to
    :attr:`body_pose_range`) and ``head_yaw`` (gimbal yaw, rad, default 0). The
    head gyro is read from ``state.extra[head_gyro_key]``.

    Robot-dependent values come from the profile. ``wheels`` is the tuple of
    wheel indices in action order (velocity-driven, must have ``default_pos`` and
    ``kp`` zero); ``vx_step`` / ``wz_step`` the per-tick ramp caps (m/s and
    rad/s); ``action_scale`` the per-joint action scale; ``body_pose_range`` the
    trained ``((pitch_lo, pitch_hi), (roll_lo, roll_hi), (height_lo, height_hi))``
    and ``body_pose_default`` its default inside that range. Joint names come
    through ``joint_names`` / ``obs_joint_names`` (base class).
    """

    accepts = (ReferenceKind.VELOCITY,)
    sends_joint_velocity = True

    def __init__(
        self,
        *,
        default_pos: Sequence[float],
        forward_fn: Callable,
        action_scale: Sequence[float],
        wheels: Sequence[int],
        vx_step: float,
        wz_step: float,
        body_pose_range: Sequence[Sequence[float]],
        body_pose_default: Sequence[float],
        head_gyro_key: str = "head_angular_velocity",
        control_hz: int = 100,
        **base,
    ) -> None:
        super().__init__(
            num_actions=NUM_ACTIONS,
            default_pos=default_pos,
            action_scale=action_scale,
            control_dt=1.0 / control_hz,
            **{"stand_command": (0.0, 0.0, 0.0), **base},
        )
        self.wheels = tuple(int(i) for i in wheels)
        if any(i < 0 or i >= NUM_ACTIONS for i in self.wheels):
            raise ValueError(f"wheels indices must be in [0, {NUM_ACTIONS}), got {self.wheels}")
        if any(self.default_pos[i] != 0.0 for i in self.wheels):
            raise ValueError("default_pos of the wheels must be 0 (they are velocity-driven)")
        if self.kp is not None and any(self.kp[i] != 0.0 for i in self.wheels):
            raise ValueError("kp of the wheels must be 0 (they are velocity-driven)")
        if self.joint_names is None or self.obs_joint_names is None:
            raise ValueError("BeniLocoController needs joint_names and obs_joint_names")
        self._obs_of_action = tuple(self.obs_joint_names.index(n) for n in self.joint_names)
        self._ramp_step = np.asarray([float(vx_step), float(wz_step)], dtype=np.float32)
        self.body_pose_range = np.asarray(body_pose_range, np.float32)
        if self.body_pose_range.shape != (3, 2):
            raise ValueError(f"body_pose_range has shape {self.body_pose_range.shape}, expected (3, 2)")
        self.body_pose_default = np.asarray(body_pose_default, np.float32)
        if self.body_pose_default.shape != (3,):
            raise ValueError(f"body_pose_default has shape {self.body_pose_default.shape}, expected (3,)")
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
        self._command = self._command + np.clip(v[[0, 2]] - self._command, -self._ramp_step, self._ramp_step)
        return self._command

    def pose_block(self, reference: Reference) -> np.ndarray:
        """Body pose (pitch, roll, height) and gimbal (yaw, enable): slots 28..33."""
        pose = np.asarray(reference.extra.get("body_pose", self.body_pose_default), np.float32).reshape(-1)
        if pose.shape != (3,):
            raise ValueError(f"body_pose has shape {pose.shape}, expected (3,)")
        lo, hi = self.body_pose_range.T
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
        default_obs[list(self._obs_of_action)] = self.default_pos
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
        for i in self.wheels:
            velocity[i] = position[i]                    # 20 a: default 0 + scaled action
            # kp is 0 on a wheel; aim at where it is so no position error shows up.
            position[i] = state.dof_pos[self._obs_of_action[i]]
        return JointTarget(position=position, kp=target.kp, kd=target.kd, velocity=velocity)


@register_controller("beni_loco")
def _build_beni(**kwargs) -> BeniLocoController:
    return BeniLocoController(**kwargs)
