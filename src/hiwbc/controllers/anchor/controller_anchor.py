"""Anchor 1 (Archon Robotics): five-point sparse targets -> motion token -> joint actions.

The deployment this follows is ``deploy/src/g1/g1_deploy_onnx_ref`` of
ArchonRobotics/anchor (``sparse_observation.cpp``, ``state_logger.cpp``,
``feedback_deployment.hpp``, ``g1_deploy_onnx_ref.cpp``). Two ONNX models at 50 Hz:

* encoder ``(327,)`` -> token ``(64,)``: ``[mode = 0, 0, 0]`` + sparse324.
* decoder ``(1319,)`` -> action ``(29,)``: token 64, sparse324, robot history 930,
  error-source bit (reference 1, reconstructed 0).

**sparse324** (term-major, 4 frames, all in the full pelvis frame): target positions
of the 5 points (60), position errors of the 4 end points against the robot's FK (48),
pelvis target rot6d (24), end-point target rot6d (96), end-point orientation errors
``R_fk^-1 R_target`` as rot6d (96). rot6d is the first two rows of the rotation
matrix, row-major. Points: pelvis, left wrist, right wrist, left ankle, right ankle.

**Reference frames** use the ``relocate`` frame (the hardware default): only positions
relative to the window's anchor pelvis matter, so any world origin works.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ...controller import Controller
from ...math_utils import quat_rotate_inverse
from ...references.clip import _qconj, _qmul, _qnormalize, _qrotate, _slerp, require_clip
from ...registry import register_controller
from ...types import BehaviorSpec, ControllerState, JointTarget, Reference, ReferenceKind

#: The five tracked points (hiRobot G1 body names), in the model's order.
ANCHOR_POINT_NAMES = ("pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link",
                      "left_ankle_roll_link", "right_ankle_roll_link")
NUM_POINTS = 5
NUM_FRAMES = 4                 # frames the observation holds
SPARSE_DIM = 324
TOKEN_DIM = 64
HISTORY_FRAMES = 10
#: Robot history terms, in decoder order.
HISTORY_TERMS = ("ang_vel", "joint_pos", "joint_vel", "last_action", "gravity")
#: Blend from the measured pose to the standing target (0.2 s at 50 Hz).
HOLD_TICKS = 10
_GRAVITY_VEC = np.array([0.0, 0.0, -1.0])
_FK_ROWS = NUM_POINTS * 7      # derived clip term: 5 positions, then 5 quaternions


# ----- geometry (quaternions [x, y, z, w]) ------------------------------------------------
def _rotmat(q: np.ndarray) -> np.ndarray:
    """``(..., 3, 3)`` rotation matrices of unit quaternions ``(..., 4)``."""
    x, y, z, w = np.moveaxis(_qnormalize(np.asarray(q, np.float64)), -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def rot6d_rows(q: np.ndarray) -> np.ndarray:
    """First two rows of the rotation matrix, row-major: ``(..., 4)`` -> ``(..., 6)``."""
    m = _rotmat(q)
    return m[..., :2, :].reshape(*m.shape[:-2], 6)


def heading_quat(q: np.ndarray) -> np.ndarray:
    """Yaw-only rotation from where ``q`` points its x axis (``calc_heading_quat_d``)."""
    m = _rotmat(q)
    yaw = np.arctan2(m[..., 1, 0], m[..., 0, 0])
    return np.stack([np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2), np.cos(yaw / 2)], -1)


def neutral_sparse324() -> np.ndarray:
    """The block sent when there is no target: zeros, rot6d identity (``NeutralSparseObservation``)."""
    out = np.zeros(SPARSE_DIM, np.float32)
    for start, size in ((108, 24), (132, 96), (228, 96)):
        out[start:start + size:6] = 1.0
        out[start + 4:start + size:6] = 1.0
    return out


def assemble_sparse324(target_pos, target_quat, root_quat, link_pos, link_quat,
                       root_pos=(0.0, 0.0, 0.0)) -> np.ndarray:
    """sparse324 from 4 target frames and the robot's FK (``BuildSparseObservationV1``).

    Args:
        target_pos: ``(4, 5, 3)`` target positions, robot world frame.
        target_quat: ``(4, 5, 4)`` target orientations ``[x, y, z, w]``.
        root_quat: ``(4,)`` the robot's base orientation.
        link_pos, link_quat: ``(5, 3)`` / ``(5, 4)`` FK of the 5 points at the robot's
            joint angles, base at ``root_pos`` with ``root_quat``.
        root_pos: The robot's base position (``(0, 0, 0)`` in the relocate frame).
    """
    tp = np.asarray(target_pos, np.float64).reshape(NUM_FRAMES, NUM_POINTS, 3)
    tq = _qnormalize(np.asarray(target_quat, np.float64).reshape(NUM_FRAMES, NUM_POINTS, 4))
    rq = np.broadcast_to(_qnormalize(np.asarray(root_quat, np.float64)), tq.shape)
    inv_root = _qconj(rq)
    lp = np.asarray(link_pos, np.float64).reshape(NUM_POINTS, 3)
    lq = _qnormalize(np.asarray(link_quat, np.float64).reshape(NUM_POINTS, 4))
    pos = _qrotate(inv_root[..., :1, :].repeat(NUM_POINTS, 1), tp - np.asarray(root_pos, float))
    err = _qrotate(inv_root[:, 1:], tp[:, 1:] - lp[None, 1:])
    local_q = _qmul(inv_root, tq)
    ori_err = _qmul(np.broadcast_to(_qconj(lq[1:]), (NUM_FRAMES, NUM_POINTS - 1, 4)), tq[:, 1:])
    out = np.concatenate([pos.reshape(-1), err.reshape(-1), rot6d_rows(local_q[:, 0]).reshape(-1),
                          rot6d_rows(local_q[:, 1:]).reshape(-1), rot6d_rows(ori_err).reshape(-1)])
    return out.astype(np.float32)


def window_targets(pos, quat) -> tuple[np.ndarray, np.ndarray]:
    """The 4 observed frames of a window, relative to its anchor pelvis (relocate).

    The newest 4 frames are observed; the frame before them anchors the positions,
    or the first frame when the window has only 4 (``sparse_observation.cpp``).
    """
    pos = np.asarray(pos, np.float64)
    quat = np.asarray(quat, np.float64)
    if pos.ndim != 3 or pos.shape[1:] != (NUM_POINTS, 3) or len(pos) < NUM_FRAMES:
        raise ValueError(f"sparse_pos must be (F >= 4, 5, 3), got {pos.shape}")
    if quat.shape != pos.shape[:2] + (4,):
        raise ValueError(f"sparse_quat must be {pos.shape[:2] + (4,)}, got {quat.shape}")
    # Anchor rejects such windows (sparse_timing.hpp Valid); normalizing would turn a zero
    # quaternion into garbage and NaN would reach the action.
    if not (np.isfinite(pos).all() and np.isfinite(quat).all()):
        raise ValueError("sparse_pos / sparse_quat contain NaN or inf")
    norm = np.linalg.norm(quat, axis=-1)
    if not ((norm > 0.5) & (norm < 1.5)).all():
        raise ValueError(f"sparse_quat must hold unit quaternions, got norms "
                         f"{norm.min():.3g} .. {norm.max():.3g}")
    begin = len(pos) - NUM_FRAMES
    origin = pos[begin - 1 if begin > 0 else 0, 0]
    return pos[begin:] - origin, _qnormalize(quat[begin:])


# ----- robot history (StateLogger) --------------------------------------------------------
def history_term(entries: Sequence[Mapping[str, np.ndarray]], term: str,
                 n: int = HISTORY_FRAMES) -> np.ndarray:
    """``n`` entries of ``term``, oldest first; missing ones repeat the oldest real entry.

    As ``StateLogger::GetLatest(n, dt)``: with fewer than ``n`` entries logged, the
    oldest real one fills the gap. ``entries`` is oldest first and must not be empty.
    """
    if not entries:
        raise ValueError("history is empty")
    picked = list(entries)[-n:]
    picked = [picked[0]] * (n - len(picked)) + picked
    return np.concatenate([np.asarray(e[term], np.float32) for e in picked])


# ----- motions ------------------------------------------------------------------------------
def load_hprime(path) -> tuple[np.ndarray, np.ndarray, float]:
    """Read an Anchor offline recording (``hprime.npz``).

    Returns ``(pos (T, 5, 3), quat (T, 5, 4) [x, y, z, w], fps)``. The file stores
    quaternions ``[w, x, y, z]``; they are converted here.
    """
    with np.load(path, allow_pickle=False) as f:
        pos = np.asarray(f["position"], np.float64)
        quat_wxyz = np.asarray(f["quaternion"], np.float64)
        fps = float(f["fps"])
    if pos.ndim != 3 or pos.shape[1:] != (NUM_POINTS, 3) or quat_wxyz.shape != pos.shape[:2] + (4,):
        raise ValueError(f"{path}: expected position (T, 5, 3) and quaternion (T, 5, 4)")
    return pos, quat_wxyz[..., [1, 2, 3, 0]], fps


class AnchorMotion:
    """A five-point recording played as a behavior (``ReferenceSource``).

    Each tick sends frames ``playhead - 1 .. playhead + 3`` (clamped), as Anchor's
    offline replay does. On the first tick the recording is turned so its first
    pelvis heading matches the robot's (``ComputeApplyDeltaHeading``).

    Args:
        pos: ``(T, 5, 3)`` world positions.
        quat: ``(T, 5, 4)`` orientations ``[x, y, z, w]``.
    """

    def __init__(self, pos: np.ndarray, quat: np.ndarray) -> None:
        self.pos = np.asarray(pos, np.float64)
        self.quat = _qnormalize(np.asarray(quat, np.float64))
        if self.pos.ndim != 3 or self.pos.shape[1:] != (NUM_POINTS, 3) or len(self.pos) == 0:
            raise ValueError(f"pos must be (T, 5, 3), got {self.pos.shape}")
        if self.quat.shape != self.pos.shape[:2] + (4,):
            raise ValueError(f"quat must be {self.pos.shape[:2] + (4,)}, got {self.quat.shape}")
        self.playhead = 0
        self._align: np.ndarray | None = None

    @property
    def done(self) -> bool:
        return self.playhead >= len(self.pos)

    def next(self, state: ControllerState) -> Reference:
        if self._align is None:
            self._align = _qmul(heading_quat(state.base_quat), _qconj(heading_quat(self.quat[0, 0])))
        idx = np.clip(self.playhead - 1 + np.arange(NUM_FRAMES + 1), 0, len(self.pos) - 1)
        self.playhead += 1
        align = np.broadcast_to(self._align, (len(idx), NUM_POINTS, 4))
        return Reference(ReferenceKind.MOTION_FRAMES, frames={
            "sparse_pos": _qrotate(align, self.pos[idx]),
            "sparse_quat": _qnormalize(_qmul(align, self.quat[idx])),
        })


class _Hold:
    """A standing target, eased into from the measured pose (``SparseStartupHold``)."""

    def __init__(self, start: tuple[np.ndarray, np.ndarray], goal: tuple[np.ndarray, np.ndarray],
                 ticks: int = HOLD_TICKS) -> None:
        self.start, self.goal, self.ticks, self.tick = start, goal, max(1, ticks), 0

    def window(self) -> tuple[np.ndarray, np.ndarray]:
        """``(4, 5, 3)`` / ``(4, 5, 4)``: 4 equal frames (alpha ``tick / ticks``, then the goal)."""
        if self.tick >= self.ticks:
            pos, quat = self.goal
        else:
            a = self.tick / self.ticks
            pos = (1.0 - a) * self.start[0] + a * self.goal[0]
            quat = _slerp(self.start[1], self.goal[1], np.full((NUM_POINTS, 1), a))
            self.tick += 1
        return (np.broadcast_to(pos, (NUM_FRAMES, NUM_POINTS, 3)),
                np.broadcast_to(quat, (NUM_FRAMES, NUM_POINTS, 4)))


# ----- the controller -------------------------------------------------------------------------
class AnchorController(Controller):
    """Anchor 1: five-point targets (``MOTION_FRAMES``) or a token (``LATENT``) -> joints.

    ``MOTION_FRAMES``: ``reference.frames`` holds ``sparse_pos (F, 5, 3)`` and
    ``sparse_quat (F, 5, 4)`` (``[x, y, z, w]``), F >= 4, in the robot's world frame
    with its heading already applied (:class:`AnchorMotion` and :meth:`clip_reference`
    do that). Only positions relative to the window's anchor pelvis matter.

    ``LATENT`` (``error_source="reconstructed"`` only): ``reference.value`` is a
    64-value token; the encoder is skipped and the target block is neutral. The
    reference source needs the five-point target that made the token, which a bare
    token does not carry, so it takes ``MOTION_FRAMES`` only (Anchor rejects a token
    without targets there too, ``SelectSparseInputAction``).

    Joint vectors are in ``joint_names`` order (IsaacLab order for the G1 model).

    Args:
        encoder_fn: ``(327,) -> (64,)`` token.
        decoder_fn: ``(1319,) -> (29,)`` raw action.
        kinematics: A ``hirobot.geometry.kinematics.Kinematics`` of the robot, or a
            zero-argument callable returning one (loaded on first use). FK of the 5
            points fills the error terms, the standing hold and clip targets.
        error_source: ``"reference"`` or ``"reconstructed"``; fixed per checkpoint run.
        motions: Behaviors: name -> ``(title, pos (T, 5, 3), quat (T, 5, 4) xyzw)``,
            sampled at ``control_dt``.
        action_clip: Raw actions are clipped to ``±action_clip``; the history keeps
            the clipped value.
    """

    accepts = (ReferenceKind.MOTION_FRAMES, ReferenceKind.LATENT)
    motion_spaces = ("joint",)

    def __init__(self, *, encoder_fn: Callable[[np.ndarray], np.ndarray],
                 decoder_fn: Callable[[np.ndarray], np.ndarray],
                 kinematics: Any, joint_names: Sequence[str], default_pos: Sequence[float],
                 action_scale: Sequence[float], kp: Sequence[float], kd: Sequence[float],
                 error_source: str = "reference",
                 point_names: Sequence[str] = ANCHOR_POINT_NAMES,
                 motions: Mapping[str, tuple[str, np.ndarray, np.ndarray]] | None = None,
                 action_clip: float = 20.0, control_dt: float = 0.02) -> None:
        super().__init__(num_actions=len(joint_names), default_pos=default_pos,
                         action_scale=action_scale, action_clip=action_clip, action_beta=1.0,
                         joint_names=joint_names, kp=kp, kd=kd, control_dt=control_dt)
        if error_source not in ("reference", "reconstructed"):
            raise ValueError(f"error_source must be 'reference' or 'reconstructed', got {error_source!r}")
        if len(point_names) != NUM_POINTS:
            raise ValueError(f"point_names needs {NUM_POINTS} bodies")
        self.error_source = error_source
        if error_source == "reference":
            self.accepts = (ReferenceKind.MOTION_FRAMES,)
        self.point_names = tuple(point_names)
        self._encoder_fn = encoder_fn
        self._decoder_fn = decoder_fn
        self._kin = kinematics
        self.motions = {k: (str(t), np.asarray(p, np.float64), _qnormalize(np.asarray(q, np.float64)))
                        for k, (t, p, q) in (motions or {}).items()}
        self._history: deque[dict[str, np.ndarray]] = deque(maxlen=HISTORY_FRAMES)
        self.token = np.zeros(TOKEN_DIM, np.float32)
        self.sparse = neutral_sparse324()
        self._clip_prev: tuple[np.ndarray, np.ndarray] | None = None

    def reset(self) -> None:
        super().reset()
        self._history.clear()
        self.token = np.zeros(TOKEN_DIM, np.float32)
        self.sparse = neutral_sparse324()
        self._clip_prev = None

    # ----- FK ---------------------------------------------------------------------------------
    @property
    def kinematics(self):
        if not hasattr(self._kin, "forward"):
            self._kin = self._kin()
        return self._kin

    def points_fk(self, joint_pos, base_quat, base_pos=(0.0, 0.0, 0.0)):
        """FK of the 5 points: ``(..., 5, 3)`` positions, ``(..., 5, 4)`` quaternions."""
        poses = self.kinematics.forward(np.asarray(joint_pos, np.float64),
                                        base_pos=np.asarray(base_pos, np.float64),
                                        base_quat=np.asarray(base_quat, np.float64),
                                        joint_names=self.joint_names)
        idx = [poses.index(b) for b in self.point_names]
        return poses.pos[..., idx, :], poses.quat[..., idx, :]

    # ----- standing --------------------------------------------------------------------------
    def stand_reference(self, state: ControllerState) -> Reference:
        """Stand at the robot's heading, eased from its measured pose over 0.2 s.

        The target is FK of the default pose under the base's heading; the first
        ticks blend from FK of the measured pose (Anchor's startup / exit hold).
        """
        start = self.points_fk(state.dof_pos, state.base_quat)
        goal = self.points_fk(self.default_pos, heading_quat(state.base_quat))
        return Reference(ReferenceKind.MOTION_FRAMES, extra={"anchor_hold": _Hold(start, goal)})

    # ----- behaviors -------------------------------------------------------------------------
    @property
    def behaviors(self) -> list[BehaviorSpec]:
        return [BehaviorSpec(name=name, description=(
            f"Play Anchor's offline recording '{title}' ({len(pos) * self.control_dt:.1f} s), "
            "then stand."))
            for name, (title, pos, _) in self.motions.items()]

    def start_behavior(self, name: str, **args) -> AnchorMotion:
        if name not in self.motions:
            return super().start_behavior(name, **args)
        if args:
            raise TypeError(f"behavior {name!r} takes no arguments, got {sorted(args)}")
        _, pos, quat = self.motions[name]
        return AnchorMotion(pos, quat)

    # ----- clips ------------------------------------------------------------------------------
    def check_clip(self, player) -> None:
        super().check_clip(player)
        require_clip(player, "Anchor", joint_names=self.joint_names, root_pos=True, root_quat=True)
        self._clip_prev = None
        if not player.has_derived("anchor_points"):
            player.add_derived("anchor_points", self._clip_term(player.joint_names))

    def _clip_term(self, clip_joint_names):
        cols = {n: i for i, n in enumerate(clip_joint_names or ())}

        def fn(frames: dict) -> np.ndarray:
            n = len(frames["root_pos"])
            q = np.broadcast_to(self.default_pos.astype(np.float64), (n, self.num_actions)).copy()
            for j, name in enumerate(self.joint_names):
                if name in cols:
                    q[:, j] = frames["joint_pos"][:, cols[name]]
            pos, quat = self.points_fk(q, frames["root_quat"], frames["root_pos"])
            for t in range(1, n):  # keep each point's quaternion on one hemisphere for resampling
                flip = np.sum(quat[t] * quat[t - 1], -1) < 0
                quat[t, flip] *= -1.0
            return np.concatenate([pos.reshape(n, -1), quat.reshape(n, -1)], 1)

        return fn

    def clip_reference(self, player, state: ControllerState) -> Reference:
        """Five-point frames from FK of a joint-space clip (heading-aligned by the player).

        The window is the previous tick's frame (the anchor) and frames
        ``current .. current + 3``, as Anchor builds planner targets.
        """
        win = player.window(NUM_FRAMES, state.base_quat)["anchor_points"]
        pos = win[:, :NUM_POINTS * 3].reshape(NUM_FRAMES, NUM_POINTS, 3)
        quat = _qnormalize(win[:, NUM_POINTS * 3:].reshape(NUM_FRAMES, NUM_POINTS, 4))
        prev = self._clip_prev if self._clip_prev is not None else (pos[0], quat[0])
        self._clip_prev = (pos[0].copy(), quat[0].copy())
        return Reference(ReferenceKind.MOTION_FRAMES, frames={
            "sparse_pos": np.concatenate([prev[0][None], pos]),
            "sparse_quat": np.concatenate([prev[1][None], quat]),
        })

    # ----- observation -------------------------------------------------------------------------
    def _target_window(self, reference: Reference):
        hold = reference.extra.get("anchor_hold")
        if hold is not None:
            return hold.window()
        frames = reference.frames or {}
        if "sparse_pos" not in frames or "sparse_quat" not in frames:
            return None
        return window_targets(frames["sparse_pos"], frames["sparse_quat"])

    def sparse_obs(self, state: ControllerState, reference: Reference) -> np.ndarray:
        """The sparse324 block for this tick (neutral when no target is needed)."""
        if reference.kind == ReferenceKind.LATENT:
            return neutral_sparse324()
        window = self._target_window(reference)
        if window is None:
            raise ValueError("Anchor needs five-point frames: reference.frames['sparse_pos'] "
                             "and ['sparse_quat']")
        link_pos, link_quat = self.points_fk(state.dof_pos, state.base_quat)
        return assemble_sparse324(window[0], window[1], state.base_quat, link_pos, link_quat)

    def encoder_obs(self, sparse: np.ndarray) -> np.ndarray:
        return np.concatenate([np.zeros(3, np.float32), sparse]).astype(np.float32)

    def _push_history(self, state: ControllerState) -> None:
        # Logged before inference: last_action is the previous tick's clipped action.
        self._history.append({
            "ang_vel": np.asarray(state.base_ang_vel, np.float32),
            "joint_pos": (np.asarray(state.dof_pos, np.float32) - self.default_pos),
            "joint_vel": np.asarray(state.dof_vel, np.float32),
            "last_action": self._last_action.copy(),
            "gravity": quat_rotate_inverse(state.base_quat, _GRAVITY_VEC),
        })

    def history_obs(self) -> np.ndarray:
        return np.concatenate([history_term(self._history, t) for t in HISTORY_TERMS])

    def observe(self, state: ControllerState, reference: Reference) -> np.ndarray:
        self.sparse = sparse = self.sparse_obs(state, reference)
        if reference.kind == ReferenceKind.LATENT:
            token = np.asarray(reference.value, np.float32).reshape(-1)
        else:
            token = np.asarray(self._encoder_fn(self.encoder_obs(sparse)), np.float32).reshape(-1)
        if token.shape != (TOKEN_DIM,):
            raise ValueError(f"motion token has shape {token.shape}, expected ({TOKEN_DIM},)")
        self.token = token
        self._push_history(state)
        source = np.array([1.0 if self.error_source == "reference" else 0.0], np.float32)
        return np.concatenate([token, sparse, self.history_obs(), source]).astype(np.float32)

    def forward(self, obs: np.ndarray) -> np.ndarray:
        return self._decoder_fn(obs)

    def _postprocess(self, raw: np.ndarray) -> np.ndarray:
        # No EMA; the history keeps the clipped action (Anchor's last_action).
        action = np.clip(raw, -self.action_clip, self.action_clip)
        self._last_action = action.copy()
        return action * self.action_scale

    def step(self, state: ControllerState, reference: Reference) -> JointTarget:
        target = super().step(state, reference)
        target.extra["motion_token"] = self.token
        return target


@register_controller("anchor")
def _build_anchor(**kwargs) -> AnchorController:
    return AnchorController(**kwargs)
