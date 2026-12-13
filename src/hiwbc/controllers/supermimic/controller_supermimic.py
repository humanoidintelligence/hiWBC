"""SuperMimic motion tracker, unofficial reproduction.

SuperMimic (arXiv 2610.28480) has no official code or weights. This controller
replicates the inference interface of `KyrieYoung926/supermimic_deploy
<https://github.com/KyrieYoung926/supermimic_deploy>`_ (MIT), whose ONNX policy
was trained with `SuperMimic-Reproduced
<https://github.com/CuboiLeo/SuperMimic-Reproduced>`_ (MIT). The source of truth
is ``controller.py`` (``tick`` / ``flatten_history``) and
``scripts/prepare_motions.py`` in that repo. Other reproductions use different,
incompatible observation layouts and are not covered.

The model takes two inputs:

- ``obs_history`` (``10 * (3n + 6)``,): 10 ticks of a proprio entry
  ``[q - q0 (n), dq (n), base ang vel (3), projected gravity (3), prev action (n)]``
  for ``n`` joints,
  laid out **term-major**: all 10 ``q - q0`` blocks, then all 10 ``dq`` blocks,
  and so on, oldest first within each term. On the first tick after
  :meth:`reset` the whole history is filled with the current entry.
- ``goal`` (``10 * (2n + 10)``,): 10 reference frames ``t .. t+9`` of a goal feature
  (see :func:`goal_features`), frame-major. A short window holds its last frame.

The action maps to ``q0 + scale * action`` with per-joint ``scale``; no EMA or
clip. The joint order is a parameter; :meth:`from_bundle` reads it, and the
per-joint ``q0`` / ``scale`` / ``kp`` / ``kd`` / ``effort``, from the bundle's
``config.json``. The released bundle is for the 29-DoF Unitree G1 (``n = 29``:
a 930-d history and a 680-d goal); its joint order is in
:mod:`hiwbc.configs.supermimic.unitree_g1`.

Reference input: ``ReferenceKind.MOTION_FRAMES`` with ``frames['goal']`` of
shape ``(T, 2n + 10)``, frame 0 being the current tick at 50 Hz. Motion playback and
goal-feature computation stay upstream.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from ...controller import Controller
from ...math_utils import gravity_orientation, quat_rotate_inverse
from ...references.clip import require_clip
from ...registry import register_controller
from ...runtime import load_onnx_runner as _load_onnx
from ...types import ControllerState, JointTarget, Reference, ReferenceKind

HISTORY_LEN = 10
FUTURE_FRAMES = 10


def obs_dim(num_joints: int) -> int:
    """Size of one proprio entry: ``3n + 6`` (93 for the 29-DoF G1)."""
    return 3 * num_joints + 6


def goal_dim(num_joints: int) -> int:
    """Size of one goal frame: ``2n + 10`` (68 for the 29-DoF G1)."""
    return 2 * num_joints + 10


def _obs_terms(n: int) -> tuple[tuple[int, int], ...]:
    """Term boundaries inside one proprio entry (``flatten_history`` in controller.py)."""
    return ((0, n), (n, 2 * n), (2 * n, 2 * n + 3), (2 * n + 3, 2 * n + 6),
            (2 * n + 6, 3 * n + 6))


def goal_features(
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    root_quat: np.ndarray,
    root_lin_vel_w: np.ndarray,
    root_ang_vel_w: np.ndarray,
    root_z: np.ndarray,
    default_pos: Sequence[float],
) -> np.ndarray:
    """Per-frame ``2n + 10``-d goal features from a 50 Hz reference motion (``n`` joints).

    Mirrors ``prepare_motions.py``: ``[q - q0 (n), dq (n), projected gravity (3),
    root ang vel in the root frame (3), root lin vel in the heading frame (3),
    root height (1)]``. ``root_quat`` is ``(T, 4)`` [x, y, z, w]; velocities are
    world frame. ``n = len(default_pos)``. Returns ``(T, 2n + 10)`` float32.
    """
    q = np.asarray(root_quat, dtype=np.float64).reshape(-1, 4)
    n = len(default_pos)
    jp = np.asarray(joint_pos, dtype=np.float32).reshape(len(q), n)
    jv = np.asarray(joint_vel, dtype=np.float32).reshape(len(q), n)
    lin = np.asarray(root_lin_vel_w, dtype=np.float64).reshape(len(q), 3)
    ang = np.asarray(root_ang_vel_w, dtype=np.float64).reshape(len(q), 3)
    z = np.asarray(root_z, dtype=np.float32).reshape(len(q), 1)
    grav = np.stack([quat_rotate_inverse(qi, np.array([0.0, 0.0, -1.0])) for qi in q])
    ang_b = np.stack([quat_rotate_inverse(qi, wi) for qi, wi in zip(q, ang)])
    x, y, zq, w = q.T
    yaw = np.arctan2(2 * (w * zq + x * y), 1 - 2 * (y * y + zq * zq))
    c, s = np.cos(yaw), np.sin(yaw)
    lin_h = np.stack([c * lin[:, 0] + s * lin[:, 1], -s * lin[:, 0] + c * lin[:, 1], lin[:, 2]], 1)
    q0 = np.asarray(default_pos, dtype=np.float32)
    return np.concatenate([jp - q0, jv, grav, ang_b, lin_h, z], axis=1).astype(np.float32)


def load_onnx_runner(path: str, *, providers: Sequence[str] | None = None) -> Callable:
    """Build a ``forward_fn((obs_history, goal)) -> action`` from the bundle's ONNX.

    A thin wrapper over :func:`hiwbc.runtime.load_onnx_runner` (one thread, as in
    supermimic_deploy); needs the ``onnx`` extra.
    """
    return _load_onnx(path, input_names=("obs_history", "goal"), providers=providers,
                      num_threads=1)


class SuperMimicController(Controller):
    """SuperMimic tracker: term-major proprio history + 10 future goal frames."""

    accepts = (ReferenceKind.MOTION_FRAMES,)

    def __init__(
        self,
        *,
        forward_fn: Callable,
        joint_names: Sequence[str],
        default_pos: Sequence[float],
        action_scale: Sequence[float],
        kp: Sequence[float] | None = None,
        kd: Sequence[float] | None = None,
        effort: Sequence[float] | None = None,
        bound_torque: bool = True,
        control_dt: float = 0.02,
    ) -> None:
        n = len(joint_names)
        super().__init__(
            num_actions=n,
            default_pos=default_pos,
            action_scale=action_scale,
            action_beta=1.0,
            joint_names=tuple(joint_names),
            kp=kp,
            kd=kd,
            control_dt=control_dt,
        )
        self._forward_fn = forward_fn
        self.effort = None if effort is None else np.asarray(effort, dtype=np.float32)
        if self.effort is not None and self.effort.shape != (n,):
            raise ValueError(f"effort has shape {self.effort.shape}, expected ({n},)")
        if bound_torque and (self.kp is None or self.kd is None or self.effort is None):
            raise ValueError("bound_torque needs kp, kd and effort")
        self.bound_torque = bound_torque
        self._history: deque[np.ndarray] = deque(maxlen=HISTORY_LEN)
        #: Proprio entry and goal frame sizes for these joints (93 / 68 on the G1).
        self.obs_dim, self.goal_dim = obs_dim(n), goal_dim(n)
        self._obs_terms = _obs_terms(n)

    @classmethod
    def from_bundle(
        cls,
        assets_dir: str | Path,
        *,
        joint_names: Sequence[str] | None = None,
        check_hash: bool = True,
        providers: Sequence[str] | None = None,
        **kwargs,
    ) -> SuperMimicController:
        """Build from a supermimic_deploy ``assets/`` dir (``config.json`` + ``policy.onnx``).

        The joint order is the bundle's ``joint_names`` with the ``_joint`` suffix
        dropped (hiRobot's names). ``joint_names``, if given, is the order the caller
        expects (a profile's robot); a bundle with another order is rejected.
        """
        assets = Path(assets_dir).expanduser()
        cfg = json.loads((assets / "config.json").read_text())
        names = tuple(n.removesuffix("_joint") for n in cfg["joint_names"])
        if cfg.get("anchor_obs") or cfg.get("motor_ids") != list(range(len(names))):
            raise ValueError("unsupported SuperMimic bundle (anchor obs or remapped motors)")
        if joint_names is not None and names != tuple(joint_names):
            raise ValueError("bundle joint order differs from the expected joint_names")
        if (cfg.get("history"), cfg.get("future_frames")) != (HISTORY_LEN, FUTURE_FRAMES):
            raise ValueError("bundle history / future_frames differ from 10 / 10")
        onnx_path = assets / "policy.onnx"
        if check_hash:
            digest = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
            if digest != cfg["onnx_sha256"]:
                raise ValueError(f"policy.onnx sha256 {digest} != config {cfg['onnx_sha256']}")
        return cls(
            forward_fn=load_onnx_runner(onnx_path, providers=providers),
            joint_names=names,
            default_pos=cfg["q0"],
            action_scale=cfg["scale"],
            kp=cfg["kp"],
            kd=cfg["kd"],
            effort=cfg["effort"],
            control_dt=cfg.get("control_dt", 0.02),
            **kwargs,
        )

    def reset(self) -> None:
        super().reset()
        self._history.clear()

    def _entry(self, state: ControllerState) -> np.ndarray:
        quat = np.asarray(state.base_quat, dtype=np.float64)
        norm = np.linalg.norm(quat)
        if not np.isfinite(norm) or not 0.5 < norm < 1.5:
            raise ValueError("invalid base quaternion")
        grav = gravity_orientation(quat / norm)
        return np.concatenate([
            state.dof_pos - self.default_pos,
            state.dof_vel,
            state.base_ang_vel,
            grav,
            self._last_action,
        ]).astype(np.float32)

    def _goal_window(self, reference: Reference) -> np.ndarray:
        frames = reference.frames
        if frames is None or "goal" not in frames:
            raise ValueError(f"SuperMimic needs reference.frames['goal'] of shape "
                             f"(T, {self.goal_dim})")
        goal = np.asarray(frames["goal"], dtype=np.float32)
        if goal.ndim != 2 or goal.shape[1] != self.goal_dim or len(goal) == 0:
            raise ValueError(f"goal has shape {goal.shape}, expected (T, {self.goal_dim})")
        idx = np.minimum(np.arange(FUTURE_FRAMES), len(goal) - 1)
        return goal[idx].reshape(-1)

    # ----- motion clips: 10 goal frames from the current one --------------------
    motion_spaces = ("joint",)

    def check_clip(self, player) -> None:
        super().check_clip(player)
        require_clip(player, "SuperMimic", joint_names=self.joint_names, root_pos=True,
                     root_quat=True)

    def clip_reference(self, player, state: ControllerState) -> Reference:
        win = player.window(FUTURE_FRAMES, state.base_quat)
        names = self.joint_names
        goal = goal_features(
            player.joints(win["joint_pos"], names, self.default_pos),
            player.joints(win["joint_vel"], names, np.zeros(self.num_actions)),
            win["root_quat"], win["root_lin_vel"], win["root_ang_vel"], win["root_z"],
            self.default_pos)
        return Reference(ReferenceKind.MOTION_FRAMES, frames={"goal": goal})

    def observe(self, state: ControllerState, reference: Reference):
        goal = self._goal_window(reference)
        entry = self._entry(state)
        if not self._history:
            self._history.extend([entry] * HISTORY_LEN)
        else:
            self._history.append(entry)
        hist = np.stack(self._history)  # (10, 3n + 6), oldest first
        obs_history = np.concatenate([hist[:, lo:hi].reshape(-1) for lo, hi in self._obs_terms])
        return obs_history.astype(np.float32), goal

    def forward(self, obs) -> np.ndarray:
        action = np.asarray(self._forward_fn(obs), dtype=np.float32).reshape(-1)
        if not np.isfinite(action).all():
            raise ValueError("SuperMimic policy returned a non-finite action")
        return action

    def step(self, state: ControllerState, reference: Reference) -> JointTarget:
        target = super().step(state, reference)
        if self.bound_torque:
            # Low-gain setpoints act as torque proxies: re-express the target so the
            # robot's PD torque is clipped at the effort limit (bounded_target).
            q = np.asarray(state.dof_pos, dtype=np.float32)
            dq = np.asarray(state.dof_vel, dtype=np.float32)
            tau = np.clip(self.kp * (target.position - q) - self.kd * dq, -self.effort, self.effort)
            target.position = (q + (tau + self.kd * dq) / self.kp).astype(np.float32)
        return target


@register_controller("supermimic")
def _build_supermimic(**kwargs) -> SuperMimicController:
    if "assets_dir" in kwargs:
        return SuperMimicController.from_bundle(kwargs.pop("assets_dir"), **kwargs)
    return SuperMimicController(**kwargs)
