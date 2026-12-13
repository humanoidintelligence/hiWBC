"""Velocity-command locomotion for EngineAI humanoids (PM01, T800): the AMP walk policies.

Replicates ``engineai_robotics_native_sdk``'s ``RlLabRunner`` (``rl_lab_runner.cc``), the
runner that deploys the AMP walking policies exported by ``engineai_rl_lab``
(``AMP-Flat-PM01-v1`` / ``AMP-Flat-T800-v1``). One frame is five terms over the policy's
``n`` joints (23 on both robots, the head excluded):

    term               width  contents
    joint_pos             n   q - default_q
    joint_vel             n   dq
    actions               n   previous action (raw policy output, after the clip)
    base_ang_vel          3   body-frame gyro, rad/s
    projected_gravity     3   body-frame gravity, (0, 0, -1) upright

The policy input stacks 15 frames **term-major, oldest first** (all 15 ``joint_pos``
frames, then all 15 ``joint_vel``, ...) and appends the raw ``[vx, vy, wz]`` command:
``5 * 15 ... + 3 = 15 * (3n + 6) + 3`` (1128 for n = 23). The first tick fills every
history frame with the current one (previous action zero). No observation scaling or
clipping: the observation normaliser is inside the ONNX. 100 Hz; the target is
``default_q + scale * clip(action, +-100)``.

Field order is safety-critical and follows ``rl_lab_runner.cc`` ``CalculateObservation``
/ ``CalculateMotorCommand`` exactly (and the training ``PolicyCfg`` in ``amp_env_cfg.py``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ...controller import Controller
from ...math_utils import gravity_orientation
from ...registry import register_controller
from ...types import ControllerState, Reference, ReferenceKind

HISTORY = 15
COMMAND_LEN = 3


class EngineAILocoController(Controller):
    """EngineAI AMP walk policy over a term-major 15-frame history plus the command.

    The VELOCITY reference is ``[vx, vy, wz]``, fed to the policy unscaled.
    """

    accepts = (ReferenceKind.VELOCITY,)

    def __init__(
        self,
        *,
        num_actions: int,
        default_pos: Sequence[float],
        forward_fn: Callable[[np.ndarray], np.ndarray],
        history_length: int = HISTORY,
        control_hz: int = 100,
        action_clip: float | None = 100.0,
        **base,
    ) -> None:
        super().__init__(
            num_actions=num_actions,
            default_pos=default_pos,
            action_clip=action_clip,
            control_dt=1.0 / control_hz,
            **{"stand_command": (0.0, 0.0, 0.0), **base},
        )
        if history_length < 1:
            raise ValueError("history_length must be >= 1")
        self._forward_fn = forward_fn
        self.history_length = history_length
        self._history: np.ndarray | None = None  # (terms, frames, width) per term, see observe

    @property
    def obs_dim(self) -> int:
        return self.history_length * (3 * self.num_actions + 6) + COMMAND_LEN

    def reset(self) -> None:
        super().reset()
        self._history = None

    def _frame(self, state: ControllerState) -> list[np.ndarray]:
        """One frame's five terms, in ``rl_lab_runner.cc`` order."""
        # The runner feeds back the clipped action; with the default +-100 clip it is the raw one.
        last = self._last_action
        if self.action_clip is not None:
            last = np.clip(last, -self.action_clip, self.action_clip)
        return [
            np.asarray(state.dof_pos, np.float32) - self.default_pos,
            np.asarray(state.dof_vel, np.float32),
            last.astype(np.float32),
            np.asarray(state.base_ang_vel, np.float32),
            gravity_orientation(np.asarray(state.base_quat, np.float32)).astype(np.float32),
        ]

    def observe(self, state: ControllerState, reference: Reference) -> np.ndarray:
        if reference.value is None:
            raise ValueError("VELOCITY reference requires a [vx, vy, wz] command in value")
        command = np.asarray(reference.value, dtype=np.float32).reshape(-1)
        if command.shape != (COMMAND_LEN,):
            raise ValueError(f"velocity command has shape {command.shape}, expected (3,)")
        frame = self._frame(state)
        if self._history is None:
            # First tick: every frame is this one (rl_lab_runner.cc ``rowwise() = row``).
            self._history = [np.tile(t, (self.history_length, 1)) for t in frame]
        else:
            for h, t in zip(self._history, frame, strict=True):
                h[:-1] = h[1:]   # drop the oldest row
                h[-1] = t        # newest last
        obs = np.concatenate([h.reshape(-1) for h in self._history] + [command]).astype(np.float32)
        if obs.shape != (self.obs_dim,):
            raise ValueError(f"observation has shape {obs.shape}, expected ({self.obs_dim},)")
        return obs

    def forward(self, obs: np.ndarray) -> np.ndarray:
        return self._forward_fn(obs)


@register_controller("engineai_loco")
def _build_engineai(**kwargs) -> EngineAILocoController:
    return EngineAILocoController(**kwargs)
