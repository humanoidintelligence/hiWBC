"""Shared base for the reference-motion trackers (Twist / BeyondMimic / ProtoMotions / KungfuBot).

These share ASAP's shape — proprioception plus reference-motion terms — but the
reference is *per-tick future-motion data*, not a phase scalar. In RoboJuDo that
data is produced by a motion Controller and read from ``ctrl_data``; in hiWBC it
arrives in ``reference.frames``, so motion playback and any body-frame transforms
stay upstream, consistent with "reference in, joint targets out".

Each tracker replicates the exact observation field order of its RoboJuDo
policy. Field order is safety-critical. Most apply no action EMA
(``action_beta=1.0``): ``last_action`` is the raw model output.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence

import numpy as np

from ..controller import Controller
from ..math_utils import matrix_from_quat, quat_conjugate, quat_mul
from ..types import ReferenceKind

GRAVITY_VEC = np.array([0.0, 0.0, -1.0], dtype=np.float32)


def axis_quat(axis: int, angle: float) -> np.ndarray:
    """[x, y, z, w] rotation of ``angle`` about body axis ``axis`` (0 = x, 1 = y, 2 = z)."""
    q = np.zeros(4)
    q[axis], q[3] = np.sin(angle / 2), np.cos(angle / 2)
    return q


def heading(q: np.ndarray) -> float:
    """Heading of a [x, y, z, w] quaternion (z of extrinsic xyz Euler angles)."""
    x, y, z, w = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def waist_chain(joint_names: Sequence[str] | None,
                waist_axes: Sequence[tuple[str, int]]) -> list[tuple[int, int]] | None:
    """``(joint index, axis)`` of each waist joint, or None if one is missing (or none given)."""
    names = list(joint_names or ())
    chain = [(names.index(j), a) for j, a in waist_axes if j in names]
    return chain if waist_axes and len(chain) == len(waist_axes) else None


def torso_quat(state, chain: list[tuple[int, int]] | None) -> np.ndarray:
    """Torso orientation [x, y, z, w]: ``state.extra["torso_quat"]``, else base x waist joints.

    The waist chain is pelvis -> waist joints in order (G1: yaw about z, roll about
    x, pitch about y), as the BeyondMimic / unitree_rl_mjlab deployments compute it.
    """
    q = state.extra.get("torso_quat")
    if q is not None:
        return np.asarray(q, np.float64)
    if chain is None:
        raise ValueError("torso orientation needs state.extra['torso_quat'] or waist_axes "
                         "whose joints are all in joint_names")
    q = np.asarray(state.base_quat, np.float64)
    for idx, axis in chain:
        q = quat_mul(q, axis_quat(axis, float(state.dof_pos[idx])))
    return np.asarray(q, np.float64)


def motion_anchor_ori_b(robot_quat: np.ndarray, motion_quat: np.ndarray) -> np.ndarray:
    """BeyondMimic / mjlab ``motion_anchor_ori_b``: the reference anchor in the robot anchor frame.

    6 values: the first two **columns** of the relative rotation matrix, row by row
    (``matrix_from_quat(q_robot^-1 q_motion)[:, :2].reshape(-1)``; mjlab
    ``tasks/tracking/mdp/observations.py``). Quaternions [x, y, z, w].
    """
    rel = quat_mul(quat_conjugate(robot_quat), motion_quat)
    return matrix_from_quat(rel)[:, :2].reshape(-1).astype(np.float32)


def heading_align(base_quat: np.ndarray, motion_quat: np.ndarray) -> np.ndarray:
    """Yaw-only rotation turning ``motion_quat``'s heading onto ``base_quat``'s, [x, y, z, w]."""
    return axis_quat(2, heading(np.asarray(base_quat, np.float64))
                     - heading(np.asarray(motion_quat, np.float64)))


def require_frames(frames: dict | None, *keys: str) -> tuple[np.ndarray, ...]:
    if frames is None:
        raise ValueError("MOTION_FRAMES reference requires frames data")
    missing = [k for k in keys if k not in frames]
    if missing:
        raise ValueError(f"reference.frames missing keys {missing}")
    return tuple(np.asarray(frames[k], dtype=np.float32).reshape(-1) for k in keys)


class TrackerBase(Controller):
    """Common history buffer + no-EMA setup for trackers."""

    accepts = (ReferenceKind.MOTION_FRAMES,)

    def __init__(
        self,
        *,
        num_actions: int,
        default_pos: Sequence[float],
        forward_fn: Callable,
        history_length: int = 0,
        action_scale: float | Sequence[float] = 1.0,
        action_clip: float | None = None,
        action_beta: float = 1.0,
        **base,
    ) -> None:
        # Most trackers apply no EMA (beta=1.0); H2H student uses 0.8.
        super().__init__(
            num_actions=num_actions,
            default_pos=default_pos,
            action_scale=action_scale,
            action_clip=action_clip,
            action_beta=action_beta,
            **base,
        )
        self._forward_fn = forward_fn
        self.history_length = history_length
        self._history: deque[np.ndarray] = deque(maxlen=history_length)

    def _reset_history(self, block_size: int) -> None:
        self._history = deque(
            [np.zeros(block_size, dtype=np.float32)] * self.history_length,
            maxlen=self.history_length,
        )

    def _history_flat(self, block_size: int) -> np.ndarray:
        if not self.history_length:
            return np.zeros(0, dtype=np.float32)
        if not self._history:
            return np.zeros(block_size * self.history_length, dtype=np.float32)
        return np.concatenate(list(self._history)).astype(np.float32)

    def forward(self, obs):
        return self._forward_fn(obs)

