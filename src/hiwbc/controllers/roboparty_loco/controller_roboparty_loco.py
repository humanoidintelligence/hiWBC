"""Velocity-command locomotion for RoboParty's humanoids (Roboto Origin / RPO, RP1).

Builds the observation RoboParty's released locomotion ONNX expect. The layout is the
training environment's (``Roboparty/robolab``, BSD-3, ``tasks/direct/base/base_env.py``
``_get_observations`` and ``mdp/observations.py`` ``flatten_history``), checked against
the values each robot's deploy config sets (``Roboparty/roboparty_inference``
``robots/<robot>/configs/*.yaml``). This is an independent implementation; no code is
taken from ``roboparty_inference``, which is GPL-3.0, like the policy files themselves
(users download those; hiWBC does not ship them). One tick holds, in this order:

    width  contents
        3  base angular velocity, body frame, rad/s         (``ang_vel``)
        3  projected gravity, body frame                    (``gravity_b``)
        3  command vx, vy (m/s), wz (rad/s), clipped        (``cmd_vel``)
        n  joint position minus default, policy order       (``dof_pos``)
        n  joint velocity, policy order                     (``dof_vel``)
        n  previous raw action                              (``last_action``)

All observation scales are 1. ``frame_stack`` ticks are stacked, oldest first and
the current tick last, either frame-major (whole ticks one after another, RPO) or
term-major (each field's frames together, RP1; robolab ``"term_major"``, the deploy
config's ``obs_major``). The first tick after a reset fills every frame, as the
IsaacLab ``CircularBuffer`` used in training does. The action is in policy order:
target = default + 0.25 a. The deploy config clips the command (``clip_cmd``) before
it reaches the observation; ``command_clip`` does the same here. Field order is
safety-critical and matches the RoboParty source exactly.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from itertools import pairwise

import numpy as np

from ...controller import Controller
from ...math_utils import gravity_orientation
from ...registry import register_controller
from ...types import ControllerState, Reference, ReferenceKind

STACK_ORDERS = ("frame_major", "term_major")


class RobopartyLocoController(Controller):
    """RoboParty velocity policy over a stacked ``9 + 3n`` observation."""

    accepts = (ReferenceKind.VELOCITY,)

    def __init__(
        self,
        *,
        num_actions: int,
        default_pos: Sequence[float],
        forward_fn: Callable[[np.ndarray], np.ndarray],
        frame_stack: int,
        stack_order: str,
        command_clip: Sequence[Sequence[float]] | None = None,
        action_scale: float = 0.25,
        control_hz: int = 50,
        **base,
    ) -> None:
        super().__init__(
            num_actions=num_actions,
            default_pos=default_pos,
            action_scale=action_scale,
            control_dt=1.0 / control_hz,
            **{"stand_command": (0.0, 0.0, 0.0), **base},
        )
        if frame_stack < 1:
            raise ValueError("frame_stack must be at least 1")
        if stack_order not in STACK_ORDERS:
            raise ValueError(f"stack_order must be one of {STACK_ORDERS}, got {stack_order!r}")
        self._forward_fn = forward_fn
        self.frame_stack = int(frame_stack)
        self.stack_order = stack_order
        self.command_clip = None
        if command_clip is not None:
            clip = np.asarray(command_clip, dtype=np.float32)
            if clip.shape != (3, 2) or np.any(clip[:, 0] > clip[:, 1]):
                raise ValueError("command_clip must be three (min, max) pairs")
            self.command_clip = clip
        self.tick_len = 9 + 3 * num_actions
        self.obs_len = self.tick_len * self.frame_stack
        self._history: deque[np.ndarray] = deque(maxlen=self.frame_stack)

    def reset(self) -> None:
        super().reset()
        self._history.clear()

    def _command(self, reference: Reference) -> np.ndarray:
        if reference.value is None:
            raise ValueError("VELOCITY reference requires a [vx, vy, wz] command in value")
        v = np.asarray(reference.value, dtype=np.float32).reshape(-1)
        if v.shape != (3,):
            raise ValueError(f"velocity command has shape {v.shape}, expected (3,)")
        if self.command_clip is not None:
            v = np.clip(v, self.command_clip[:, 0], self.command_clip[:, 1])
        return v

    def tick(self, state: ControllerState, reference: Reference) -> np.ndarray:
        """This tick's ``9 + 3n`` fields, before stacking."""
        obs = np.concatenate([
            state.base_ang_vel,
            gravity_orientation(state.base_quat),
            self._command(reference),
            state.dof_pos - self.default_pos,
            state.dof_vel,
            self._last_action,
        ]).astype(np.float32)
        if obs.shape != (self.tick_len,):
            raise ValueError(f"observation tick has shape {obs.shape}, expected ({self.tick_len},)")
        return obs

    def observe(self, state: ControllerState, reference: Reference) -> np.ndarray:
        obs = self.tick(state, reference)
        if not self._history:
            self._history.extend([obs] * self.frame_stack)   # first tick fills every frame
        else:
            self._history.append(obs)
        frames = np.stack(self._history)                     # (frame_stack, tick_len), oldest first
        if self.stack_order == "frame_major":
            return frames.reshape(-1)
        n = self.num_actions
        bounds = np.cumsum([0, 3, 3, 3, n, n, n])
        return np.concatenate(
            [frames[:, a:b].reshape(-1) for a, b in pairwise(bounds)])

    def forward(self, obs: np.ndarray) -> np.ndarray:
        return self._forward_fn(obs)


@register_controller("roboparty_loco")
def _build_roboparty(**kwargs) -> RobopartyLocoController:
    return RobopartyLocoController(**kwargs)
