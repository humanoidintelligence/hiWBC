"""``manager_policy``: a policy exported by a manager-based trainer (mjlab), observation from its metadata.

mjlab writes the actor observation layout into every ONNX export
(``mjlab/rl/exporter_utils.py`` ``get_base_metadata``): the term names in order,
each term's scale, clip, history length and history flattening, plus the joint
table (names, default pose, stiffness, damping, action scale). This controller
builds the observation from that table instead of a hand-written ``observe``:

* each name in ``observation_names`` is looked up in the observation-term
  registry (:func:`register_obs_term`), which says how to compute it from
  ``ControllerState`` / ``Reference`` and how many values it has;
* each term is processed in mjlab's order without noise and delay:
  compute -> clip -> scale -> history (``managers/observation_manager.py``
  ``compute_group``);
* history is per term, oldest first, and a fresh buffer is filled with its
  first frame (``utils/buffers/circular_buffer.py`` ``buffer`` / ``append``),
  so the vector is ``[A_t-H+1 .. A_t, B_t-H+1 .. B_t, ...]``.

The action is mjlab's ``JointPositionAction``: ``default + scale * a``, no clip,
no smoothing. ``actions`` in the observation is the previous raw action.

A checkpoint that cannot be laid out exactly is refused at construction
(:class:`MetadataError`): a required key missing, a term with no registered
computation, a term whose size does not add up to the model input, a joint the
robot does not have, or a layout this controller does not reproduce (unflattened
history). A policy fed a wrongly laid-out observation still outputs actions.

Other packages add terms through the ``hiwbc.obs_terms`` entry-point group: each
entry is a module that calls :func:`register_obs_term` when imported.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ...controller import Controller
from ...math_utils import gravity_orientation, quat_mul
from ...registry import register_controller
from ...types import BehaviorSpec, ControllerState, Reference, ReferenceKind, ReferenceSource
from .._tracker import heading_align, motion_anchor_ori_b, require_frames, torso_quat, waist_chain

__all__ = [
    "REQUIRED_KEYS",
    "ManagerPolicyController",
    "ManagerSpec",
    "MetadataError",
    "ObsTerm",
    "TermSpec",
    "parse_metadata",
    "register_obs_term",
]

#: Metadata keys every export must carry (``run_path`` and task-specific keys are optional).
REQUIRED_KEYS = (
    "joint_names", "joint_stiffness", "joint_damping", "default_joint_pos", "action_scale",
    "command_names", "observation_names", "observation_terms_scale", "observation_terms_clip",
    "observation_terms_history_length", "observation_terms_flatten_history_dim",
)  # fmt: skip
_PER_TERM = ("observation_terms_scale", "observation_terms_clip",
             "observation_terms_history_length", "observation_terms_flatten_history_dim")


class MetadataError(ValueError):
    """The checkpoint's metadata does not describe an observation this controller can build."""


# ----- metadata ------------------------------------------------------------------
@dataclass(frozen=True)
class TermSpec:
    """One actor observation term as the export describes it."""

    name: str
    scale: np.ndarray          # () or (dim,)
    clip: tuple[float, float]  # (-inf, inf) = none
    history_length: int        # 0 = no history (one frame)
    flatten_history: bool


@dataclass(frozen=True)
class ManagerSpec:
    """The parsed metadata: joint table and observation layout."""

    joint_names: tuple[str, ...]   # hiRobot names (``_joint`` suffix removed)
    default_pos: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    action_scale: np.ndarray       # () or (num_joints,)
    command_names: tuple[str, ...]
    terms: tuple[TermSpec, ...]


def _csv(meta: Mapping[str, str], key: str) -> list[str]:
    value = str(meta[key]).strip()
    return [x.strip() for x in value.split(",")] if value else []


def _float(text: str, key: str) -> float:
    if text in ("True", "False"):
        return float(text == "True")
    try:
        return float(text)
    except ValueError:
        raise MetadataError(f"metadata {key!r}: {text!r} is not a number") from None


def _floats(meta: Mapping[str, str], key: str) -> np.ndarray:
    return np.array([_float(x, key) for x in _csv(meta, key)], dtype=np.float32)


def parse_metadata(meta: Mapping[str, str]) -> ManagerSpec:
    """Parse mjlab's ONNX custom metadata (all values are strings).

    Lists are comma-separated; an entry that is itself a list (a ``[min, max]``
    clip, a per-dimension scale) is ``;``-separated. Numbers are written with 3
    decimals, booleans and integers included (``1.000``, ``0.000``).

    The four ``observation_terms_*`` keys are all required, except that an export
    with none of them is read as scale 1, no clip and no history for every term:
    that is the format of the older whole_body_tracking (BeyondMimic) exporter. An
    export with only some of them is refused.
    """
    missing = [k for k in REQUIRED_KEYS if k not in meta]
    if missing and sorted(missing) == sorted(_PER_TERM):
        # Older whole_body_tracking exports (the released BeyondMimic G1 checkpoints)
        # write no per-term keys; that exporter had no per-term scale, clip or history.
        n = len(_csv(meta, "observation_names"))
        meta = {**meta, "observation_terms_scale": ",".join(["1"] * n),
                "observation_terms_clip": ",".join(["-inf;inf"] * n),
                "observation_terms_history_length": ",".join(["0"] * n),
                "observation_terms_flatten_history_dim": ",".join(["1"] * n)}
    elif missing:
        raise MetadataError(f"metadata is missing required key(s) {missing}")
    joints = tuple(n.removesuffix("_joint") for n in _csv(meta, "joint_names"))
    if not joints or len(set(joints)) != len(joints):
        raise MetadataError(f"metadata joint_names is empty or repeats a joint: {joints}")
    table = {k: _floats(meta, k) for k in ("default_joint_pos", "joint_stiffness", "joint_damping")}
    for key, v in table.items():
        if v.shape != (len(joints),):
            raise MetadataError(f"metadata {key!r} has {v.size} values for {len(joints)} joints")
    scale = _floats(meta, "action_scale")
    if scale.size == 1:
        scale = scale.reshape(())
    elif scale.shape != (len(joints),):
        raise MetadataError(f"metadata 'action_scale' has {scale.size} values for {len(joints)} joints")

    names = _csv(meta, "observation_names")
    if not names or len(set(names)) != len(names):
        raise MetadataError(f"metadata observation_names is empty or repeats a term: {names}")
    per_term = {k: _csv(meta, k) for k in _PER_TERM}
    for key, values in per_term.items():
        if len(values) != len(names):
            raise MetadataError(f"metadata {key!r} has {len(values)} entries for {len(names)} terms")
    terms = []
    for i, name in enumerate(names):
        s = np.array([_float(x, "observation_terms_scale")
                      for x in per_term["observation_terms_scale"][i].split(";")], np.float32)
        clip = [_float(x, "observation_terms_clip")
                for x in per_term["observation_terms_clip"][i].split(";")]
        if len(clip) != 2 or not clip[0] <= clip[1]:
            raise MetadataError(f"term {name!r}: clip {clip} is not a [min, max] pair")
        hist = _float(per_term["observation_terms_history_length"][i], "history_length")
        if hist < 0 or hist != int(hist):
            raise MetadataError(f"term {name!r}: history_length {hist} is not a whole number >= 0")
        flat = _float(per_term["observation_terms_flatten_history_dim"][i], "flatten_history_dim")
        terms.append(TermSpec(name=name, scale=s.reshape(()) if s.size == 1 else s,
                              clip=(clip[0], clip[1]), history_length=int(hist),
                              flatten_history=bool(flat)))
    return ManagerSpec(joint_names=joints, default_pos=table["default_joint_pos"],
                       kp=table["joint_stiffness"], kd=table["joint_damping"], action_scale=scale,
                       command_names=tuple(_csv(meta, "command_names")), terms=tuple(terms))


# ----- observation-term registry --------------------------------------------------
TermFn = Callable[["ManagerPolicyController", ControllerState, Reference], np.ndarray]


@dataclass(frozen=True)
class ObsTerm:
    """How to compute one observation term: ``fn(ctrl, state, reference)`` and its size."""

    fn: TermFn
    dim: int | Callable[[ManagerPolicyController], int]

    def size(self, ctrl: ManagerPolicyController) -> int:
        return int(self.dim(ctrl) if callable(self.dim) else self.dim)


_OBS_TERMS: dict[tuple[str, str | None], ObsTerm] = {}
_PLUGINS_LOADED = False


def register_obs_term(name: str, *, dim: int | Callable[[ManagerPolicyController], int],
                      command: str | None = None) -> Callable[[TermFn], TermFn]:
    """Decorator: register how to compute the observation term ``name``.

    ``dim`` is the term's size for one frame, or a function of the controller
    (``lambda c: c.num_actions``). ``command`` restricts the entry to exports whose
    ``command_names`` contain it: the same term name can mean different things in
    different tasks (``command`` is ``[vx, vy, wz]`` for mjlab's ``twist`` command).
    An entry for a command takes precedence over one without.
    """
    key = (name, command)

    def deco(fn: TermFn) -> TermFn:
        if key in _OBS_TERMS:
            raise ValueError(f"observation term {name!r} (command={command!r}) already registered")
        _OBS_TERMS[key] = ObsTerm(fn=fn, dim=dim)
        return fn

    return deco


def _load_plugins() -> None:
    global _PLUGINS_LOADED
    if _PLUGINS_LOADED:
        return
    _PLUGINS_LOADED = True
    from importlib.metadata import entry_points

    for ep in entry_points(group="hiwbc.obs_terms"):
        ep.load()


def _lookup(name: str, command_names: Sequence[str]) -> ObsTerm | None:
    _load_plugins()
    for cmd in command_names:
        if (name, cmd) in _OBS_TERMS:
            return _OBS_TERMS[(name, cmd)]
    return _OBS_TERMS.get((name, None))


# Built-in terms: mjlab's velocity task (tasks/velocity/velocity_env_cfg.py actor_terms).
@register_obs_term("base_lin_vel", dim=3)
def _base_lin_vel(ctrl, state, reference):
    # mjlab reads it from a velocimeter at the IMU site (G1: imu_in_pelvis), not the root.
    if state.base_lin_vel is None:
        raise ValueError("this policy observes base_lin_vel; the state has none "
                         "(the robot reports no base linear velocity)")
    return np.asarray(state.base_lin_vel, np.float64) + np.cross(state.base_ang_vel,
                                                                  ctrl.imu_offset)


@register_obs_term("base_ang_vel", dim=3)
def _base_ang_vel(ctrl, state, reference):
    return state.base_ang_vel   # a gyro reads the body's angular velocity anywhere on it


@register_obs_term("projected_gravity", dim=3)
def _projected_gravity(ctrl, state, reference):
    return gravity_orientation(state.base_quat)


@register_obs_term("joint_pos", dim=lambda c: c.num_actions)
def _joint_pos(ctrl, state, reference):
    return state.dof_pos - ctrl.default_pos


@register_obs_term("joint_vel", dim=lambda c: c.num_actions)
def _joint_vel(ctrl, state, reference):
    return state.dof_vel   # mjlab's default joint velocity is 0


@register_obs_term("actions", dim=lambda c: c.num_actions)
def _actions(ctrl, state, reference):
    return ctrl._last_action   # the previous raw policy output (before scale / offset)


@register_obs_term("command", dim=3, command="twist")
def _twist_command(ctrl, state, reference):
    if reference.value is None:
        raise ValueError("VELOCITY reference requires a [vx, vy, wz] command in value")
    cmd = np.asarray(reference.value, np.float32).reshape(-1)
    if cmd.shape != (3,):
        raise ValueError(f"velocity command has shape {cmd.shape}, expected (3,)")
    return cmd


# mjlab's tracking task (tasks/tracking/tracking_env_cfg.py actor_terms, command "motion").
# The reference comes in reference.frames, as for the other trackers: the baked-motion
# behavior below fills it, or any upstream that computes the same quantities.
def _frame(name):
    def fn(ctrl, state, reference):
        (x,) = require_frames(reference.frames, name)
        return x
    return fn


#: The motion command: reference ``joint_pos`` then ``joint_vel`` (mdp/commands.py ``command``).
register_obs_term("command", dim=lambda c: 2 * c.num_actions, command="motion")(_frame("command"))
#: Reference anchor position in the robot anchor frame (3).
register_obs_term("motion_anchor_pos_b", dim=3, command="motion")(_frame("motion_anchor_pos_b"))
#: Reference anchor orientation in the robot anchor frame: rotation-matrix columns 0-1 (6),
#: see :func:`hiwbc.controllers._tracker.motion_anchor_ori_b`.
register_obs_term("motion_anchor_ori_b", dim=6, command="motion")(_frame("motion_anchor_ori_b"))


# ----- controller --------------------------------------------------------------
class ManagerPolicyController(Controller):
    """A manager-based export, laid out from its metadata.

    Args:
        metadata: the export's custom metadata (string values, as onnxruntime returns them).
        obs_dim: the model's input size; the terms must add up to it.
        forward_fn: the model forward, ``obs -> raw action``.
        robot_joint_names: the robot's joints; every joint in the metadata must be one
            of them. ``None`` skips the check (a bare controller in a test).
        imu_offset: position of the IMU the policy was trained with, in the base frame
            (m). ``base_lin_vel`` is the velocity there: ``v + w x imu_offset``.
        control_dt: control period (s); the export does not record it.
        joint_table: replaces the metadata's ``default_pos`` / ``kp`` / ``kd`` /
            ``action_scale`` (each optional), e.g. with full-precision values (the
            export rounds to 3 decimals). Each must agree with the metadata within
            that rounding.
        motion_fn: for a tracking export (``command_names`` has ``motion``) that
            carries its motion: ``motion_fn(time_step) -> {joint_pos, joint_vel,
            body_quat_w}``, the reference the model outputs for that frame
            (``body_quat_w`` [w, x, y, z] per ``body_names`` entry). Enables the
            behavior ``motion_name``.
        motion_name: behavior name of the carried motion.
        motion_frames: frames in the carried motion.
        waist_axes: ``(joint, axis)`` chain from the base to the anchor body, for
            the robot anchor orientation when ``state.extra["torso_quat"]`` is not
            given (G1: ``beyondmimic_tracker``'s ``G1_WAIST_AXES``).

    A velocity export (``twist``) accepts ``VELOCITY``; a tracking export
    (``motion``) accepts ``MOTION_FRAMES``, with ``command``, ``motion_anchor_ori_b``
    and, if observed, ``motion_anchor_pos_b`` in ``reference.frames``.
    """

    def __init__(
        self,
        *,
        metadata: Mapping[str, str],
        obs_dim: int,
        forward_fn: Callable[[np.ndarray], np.ndarray],
        robot_joint_names: Sequence[str] | None = None,
        imu_offset: Sequence[float] = (0.0, 0.0, 0.0),
        control_dt: float = 0.02,
        joint_table: Mapping[str, Sequence[float]] | None = None,
        velocity_limits: Sequence[Sequence[float]] | None = None,
        motion_fn: Callable[[int], Mapping[str, np.ndarray]] | None = None,
        motion_name: str | None = None,
        motion_frames: int | None = None,
        waist_axes: Sequence[tuple[str, int]] = (),
    ) -> None:
        spec = parse_metadata(metadata)
        tracking = "motion" in spec.command_names
        self.accepts = (ReferenceKind.MOTION_FRAMES,) if tracking else (ReferenceKind.VELOCITY,)
        if robot_joint_names is not None:
            unknown = [n for n in spec.joint_names if n not in set(robot_joint_names)]
            if unknown:
                raise MetadataError(f"policy joints {unknown} are not on the robot")
        table = {"default_pos": spec.default_pos, "kp": spec.kp, "kd": spec.kd,
                 "action_scale": spec.action_scale}
        for key, value in (joint_table or {}).items():
            if key not in table:
                raise ValueError(f"joint_table key {key!r} is not one of {sorted(table)}")
            value = np.asarray(value, np.float32)
            if value.shape != np.shape(table[key]) and not (
                    key == "action_scale" and value.shape == (len(spec.joint_names),)):
                raise ValueError(f"joint_table {key!r} has shape {value.shape}")
            if not np.allclose(value, table[key], rtol=0, atol=6e-4):
                raise ValueError(f"joint_table {key!r} disagrees with the metadata beyond rounding")
            table[key] = value
        super().__init__(
            num_actions=len(spec.joint_names), default_pos=table["default_pos"],
            action_scale=table["action_scale"], action_clip=None, action_beta=1.0,
            joint_names=spec.joint_names, kp=table["kp"], kd=table["kd"],
            control_dt=control_dt, stand_command=None if tracking else (0.0, 0.0, 0.0),
            velocity_limits=None if tracking else velocity_limits,
        )
        self.spec = spec
        self._motion_fn = motion_fn
        self.motion_name = motion_name
        self.motion_frames = motion_frames
        self.anchor_body_index: int | None = None
        self.start_pos: np.ndarray | None = None
        self._waist = waist_chain(spec.joint_names, waist_axes)
        if motion_fn is not None:
            if not tracking:
                raise MetadataError("motion_fn given for an export without a 'motion' command")
            if not motion_name or not motion_frames or motion_frames < 1:
                raise ValueError("motion_fn needs motion_name and motion_frames >= 1")
            bodies = _csv(metadata, "body_names") if "body_names" in metadata else []
            anchor = str(metadata.get("anchor_body_name", ""))
            if anchor not in bodies:
                raise MetadataError(f"anchor_body_name {anchor!r} is not in body_names {bodies}")
            self.anchor_body_index = bodies.index(anchor)
            self.start_pos = np.asarray(motion_fn(0)["joint_pos"], np.float32).reshape(-1)
            if self.start_pos.shape != (self.num_actions,):
                raise MetadataError(f"the motion has {self.start_pos.size} joints, "
                                    f"the policy {self.num_actions}")
        self.imu_offset = np.asarray(imu_offset, np.float64).reshape(3)
        self._forward_fn = forward_fn
        self._terms: list[tuple[TermSpec, ObsTerm, int]] = []
        unregistered = [t.name for t in spec.terms if _lookup(t.name, spec.command_names) is None]
        if unregistered:
            raise MetadataError(
                f"observation term(s) {unregistered} have no registered computation "
                f"(command_names={list(spec.command_names)}); register them with "
                "hiwbc.controllers.manager_policy.register_obs_term")
        total = 0
        for t in spec.terms:
            term = _lookup(t.name, spec.command_names)
            dim = term.size(self)
            if t.scale.shape not in ((), (dim,)):
                raise MetadataError(f"term {t.name!r}: scale has {t.scale.size} values for {dim}")
            if t.history_length and not t.flatten_history:
                raise MetadataError(f"term {t.name!r}: unflattened history is not supported")
            self._terms.append((t, term, dim))
            total += dim * max(t.history_length, 1)
        if total != obs_dim:
            sizes = {t.name: d * max(t.history_length, 1) for t, _, d in self._terms}
            raise MetadataError(f"terms add up to {total} values {sizes}, the model takes {obs_dim}")
        self.obs_dim = obs_dim
        self._history: dict[str, deque] = {}

    @property
    def observation_layout(self) -> list[tuple[str, int, int]]:
        """``(term, values per frame, frames)`` in observation order."""
        return [(t.name, d, max(t.history_length, 1)) for t, _, d in self._terms]

    def reset(self) -> None:
        super().reset()
        self._history = {}

    def observe(self, state: ControllerState, reference: Reference) -> np.ndarray:
        parts = []
        for t, term, dim in self._terms:
            x = np.asarray(term.fn(self, state, reference), np.float32).reshape(-1)
            if x.shape != (dim,):
                raise ValueError(f"term {t.name!r} computed {x.size} values, expected {dim}")
            if t.clip != (-np.inf, np.inf):
                x = np.clip(x, t.clip[0], t.clip[1])
            x = (x * t.scale).astype(np.float32)
            if t.history_length:
                buf = self._history.get(t.name)
                if buf is None:   # a fresh buffer starts filled with its first frame
                    buf = self._history[t.name] = deque([x] * t.history_length,
                                                        maxlen=t.history_length)
                else:
                    buf.append(x)
                parts.extend(buf)   # oldest first
            else:
                parts.append(x)
        return np.concatenate(parts).astype(np.float32)

    def forward(self, obs: np.ndarray) -> np.ndarray:
        return self._forward_fn(obs)

    # ----- behavior: the motion a tracking export carries ------------------------
    @property
    def behaviors(self) -> list[BehaviorSpec]:
        if self._motion_fn is None:
            return []
        needs = (" Needs base_lin_vel in the state."
                 if any(t.name == "base_lin_vel" for t in self.spec.terms) else "")
        return [BehaviorSpec(
            name=self.motion_name,
            description=(f"Play the motion trained into this checkpoint "
                         f"({(self.motion_frames - 1) * self.control_dt:g} s).{needs}"),
            start_pos=tuple(float(x) for x in self.start_pos),
        )]

    def start_behavior(self, name: str, **args) -> ReferenceSource:
        if self._motion_fn is None or name != self.motion_name:
            return super().start_behavior(name, **args)
        if args:
            raise TypeError(f"behavior {name!r} takes no arguments, got {sorted(args)}")
        self.reset()
        return _CarriedMotion(self)

    def torso_quat(self, state: ControllerState) -> np.ndarray:
        """Robot anchor orientation [x, y, z, w]: ``extra["torso_quat"]`` or base + waist joints."""
        return torso_quat(state, self._waist)


class _CarriedMotion:
    """Plays a tracking export's own motion, frame ``k`` at tick ``k``.

    This is mjlab's timing: the observation is computed after the motion command
    advanced (``envs/manager_based_rl_env.py`` ``step``: command, then
    observation), and a reset observes frame 0 with ``actions`` zero. After the
    last frame it holds that frame (the export clamps ``time_step``) and is done.

    The reference anchor is turned, yaw only, so its heading matches the robot
    anchor's at the first tick (unitree_rl_mjlab ``State_Mimic`` ``init_quat``):
    mjlab starts the robot on the motion's first frame, where the two coincide.
    ``motion_anchor_pos_b`` is zero: hiWBC has no torso position estimate (the
    BeyondMimic deployments do the same).
    """

    def __init__(self, ctrl: ManagerPolicyController) -> None:
        self._ctrl = ctrl
        self._t = 0
        self._align: np.ndarray | None = None

    @property
    def done(self) -> bool:
        return self._t >= self._ctrl.motion_frames

    def next(self, state: ControllerState) -> Reference:
        c = self._ctrl
        t = min(self._t, c.motion_frames - 1)
        out = c._motion_fn(t)
        anchor = np.asarray(out["body_quat_w"], np.float64).reshape(-1, 4)[c.anchor_body_index]
        anchor = anchor[[1, 2, 3, 0]]   # wxyz -> xyzw
        robot = c.torso_quat(state)
        if self._align is None:
            self._align = heading_align(robot, anchor)
        frames = {
            "command": np.concatenate([np.asarray(out["joint_pos"]).reshape(-1),
                                       np.asarray(out["joint_vel"]).reshape(-1)]).astype(np.float32),
            "motion_anchor_pos_b": np.zeros(3, np.float32),
            "motion_anchor_ori_b": motion_anchor_ori_b(robot, quat_mul(self._align, anchor)),
        }
        self._t += 1
        return Reference(ReferenceKind.MOTION_FRAMES, frames=frames, extra={"time_step": t})


@register_controller("manager_policy")
def _build_manager(**kwargs) -> ManagerPolicyController:
    return ManagerPolicyController(**kwargs)
