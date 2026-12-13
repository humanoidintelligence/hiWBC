"""Velocity-command locomotion for Pollen Robotics' Microduck.

Replicates the 61-D "legacy" observation of ``pollen-robotics/microduck``
(``duck-control/src/obs.rs``), which every walking and standing policy in
``pollen-robotics/microduck-policies`` is exported against (``obs[1,61] ->
actions[1,14]``, 50 Hz). No scaling, history, or gait phase:

    index   width  contents
    0..3        3  gyro, trunk frame, rad/s
    3..6        3  projected gravity, trunk frame
    6..20      14  joint position minus home pose
    20..34     14  joint velocity
    34..48     14  previous action (raw policy output)
    48..61     13  command: vx vy wz | neck_pitch head_pitch head_yaw head_roll
                   | body x y z roll pitch yaw  (x, y, yaw always 0)

The 14 joints are the policy's (the mouth is not one; the robot holds it).
The target is ``home + action``: action scale 1, no clip, no smoothing.
Field order is safety-critical and matches ``obs.rs`` exactly.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ...controller import Controller
from ...math_utils import gravity_orientation
from ...registry import register_controller
from ...types import ControllerState, Reference, ReferenceKind

OBS_LEN = 61
NUM_ACTIONS = 14
COMMAND_LEN = 13


class MicroduckLocoController(Controller):
    """Microduck walk / stand policy over the 61-D observation.

    The VELOCITY reference is ``[vx, vy, wz]``. Two optional entries in
    ``reference.extra`` fill the rest of the command block, zero when absent:
    ``head_pose`` (neck_pitch, head_pitch, head_yaw, head_roll offsets, rad) and
    ``body_pose`` (z m, roll rad, pitch rad).
    """

    accepts = (ReferenceKind.VELOCITY,)

    def __init__(
        self,
        *,
        default_pos: Sequence[float],
        forward_fn: Callable[[np.ndarray], np.ndarray],
        control_hz: int = 50,
        **base,
    ) -> None:
        super().__init__(
            num_actions=NUM_ACTIONS,
            default_pos=default_pos,
            control_dt=1.0 / control_hz,
            **{"stand_command": (0.0, 0.0, 0.0), **base},
        )
        self._forward_fn = forward_fn

    @staticmethod
    def _vector(value, width: int, name: str) -> np.ndarray:
        v = np.asarray(value, dtype=np.float32).reshape(-1)
        if v.shape != (width,):
            raise ValueError(f"{name} has shape {v.shape}, expected ({width},)")
        return v

    def command_block(self, reference: Reference) -> np.ndarray:
        """The 13 command slots, in ``obs.rs`` ``command_block`` order."""
        if reference.value is None:
            raise ValueError("VELOCITY reference requires a [vx, vy, wz] command in value")
        twist = self._vector(reference.value, 3, "velocity command")
        head = self._vector(reference.extra.get("head_pose", np.zeros(4)), 4, "head_pose")
        z, roll, pitch = self._vector(reference.extra.get("body_pose", np.zeros(3)), 3, "body_pose")
        return np.concatenate(
            [twist, head, np.array([0.0, 0.0, z, roll, pitch, 0.0], dtype=np.float32)])

    def observe(self, state: ControllerState, reference: Reference) -> np.ndarray:
        obs = np.concatenate([
            state.base_ang_vel,
            gravity_orientation(state.base_quat),
            state.dof_pos - self.default_pos,
            state.dof_vel,
            self._last_action,
            self.command_block(reference),
        ]).astype(np.float32)
        if obs.shape != (OBS_LEN,):
            raise ValueError(f"observation has shape {obs.shape}, expected ({OBS_LEN},)")
        return obs

    def forward(self, obs: np.ndarray) -> np.ndarray:
        return self._forward_fn(obs)


@register_controller("microduck_loco")
def _build_microduck(**kwargs) -> MicroduckLocoController:
    return MicroduckLocoController(**kwargs)
