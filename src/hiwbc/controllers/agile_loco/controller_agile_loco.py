"""Velocity-command locomotion exported by NVIDIA's WBC-AGILE (a LEAPP bundle).

WBC-AGILE (``nvidia-isaac/WBC-AGILE``) exports a policy as a LEAPP bundle: an
ONNX that builds its own observation from raw state, a YAML that describes it
and the initial values of its history buffers (:mod:`.bundle`). The deployment
feeds, each tick, in this order (the YAML's ``isaaclab_connection`` names):

    input          shape   contents
    root_ang_vel_b  (3,)   base angular velocity, body frame (``state.base_ang_vel``)
    root_quat_w     (4,)   base orientation, qx qy qz qw (``state.base_quat``)
    base_velocity   (3,)   command vx, vy (m/s), wz (rad/s)
    joint_pos       (N,)   every joint's position, the YAML's joint order
    joint_vel       (N,)   every joint's velocity, same order

The ONNX returns the driven joints' absolute position targets and their PD gains
(``joint_pos``, ``joint_pos_kp_gains``, ``joint_pos_kd_gains``), and its history
outputs, which the runner feeds back (``agile/sim2mujoco/leapp.py``
``LeappPolicyController.process``). The joint order and names come from the
bundle, so this controller has no robot constants of its own.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ...controller import Controller
from ...registry import register_controller
from ...types import ControllerState, JointTarget, Reference, ReferenceKind


class AgileLocoController(Controller):
    """A WBC-AGILE velocity policy over raw state.

    The VELOCITY reference is ``[vx, vy, wz]``. ``obs_joint_names`` lists every
    joint the bundle reads (its ``joint_pos`` input order) and ``joint_names`` the
    ones it drives (its output order). ``forward_fn`` takes the tuple
    :meth:`observe` returns and gives ``[target, kp, kd]`` concatenated
    (:func:`~hiwbc.controllers.agile_loco.bundle.load_bundle_runner`).

    ``default_pos``, ``kp`` and ``kd`` are the bundle's defaults for the driven
    joints. They are used where no policy output is: ``WbcRobot``'s start ramp
    and its stand-without-reference hold. :meth:`step` sends the policy's own
    targets and gains instead.
    """

    accepts = (ReferenceKind.VELOCITY,)

    def __init__(self, *, default_pos: Sequence[float], forward_fn: Callable,
                 control_hz: float = 50.0, **base) -> None:
        super().__init__(num_actions=len(default_pos), default_pos=default_pos,
                         control_dt=1.0 / control_hz,
                         **{"stand_command": (0.0, 0.0, 0.0), **base})
        if self.joint_names is None or self.obs_joint_names is None:
            raise ValueError("AgileLocoController needs joint_names and obs_joint_names")
        missing = [n for n in self.joint_names if n not in self.obs_joint_names]
        if missing:
            raise ValueError(f"driven joints {missing} are not in obs_joint_names")
        self._forward_fn = forward_fn

    def observe(self, state: ControllerState, reference: Reference):
        if reference.value is None:
            raise ValueError("VELOCITY reference requires a [vx, vy, wz] command in value")
        cmd = np.asarray(reference.value, dtype=np.float32).reshape(-1)
        if cmd.shape != (3,):
            raise ValueError(f"velocity command has shape {cmd.shape}, expected (3,)")
        n = len(self.obs_joint_names)
        pos = np.asarray(state.dof_pos, np.float32).reshape(-1)
        vel = np.asarray(state.dof_vel, np.float32).reshape(-1)
        if pos.shape != (n,) or vel.shape != (n,):
            raise ValueError(f"dof_pos / dof_vel have shapes {pos.shape} / {vel.shape}, "
                             f"expected ({n},)")
        return (np.asarray(state.base_ang_vel, np.float32).reshape(3),
                np.asarray(state.base_quat, np.float32).reshape(4), cmd, pos, vel)

    def forward(self, obs) -> np.ndarray:
        return self._forward_fn(obs)

    def step(self, state: ControllerState, reference: Reference) -> JointTarget:
        """The policy's targets and gains for one tick.

        Overrides the base ``step``, which would add ``default_pos`` to the output
        and send the constructor's gains. The bundle's ``joint_pos`` output is
        already an absolute target (the action scale and default offset are inside
        the ONNX), and its gains come with it each tick.
        """
        if reference.kind not in self.accepts:
            raise ValueError(f"{type(self).__name__} accepts VELOCITY, got {reference.kind.value}")
        n = self.num_actions
        raw = np.asarray(self.forward(self.observe(state, reference)), np.float32).reshape(-1)
        if raw.shape != (3 * n,):
            raise ValueError(f"forward returned shape {raw.shape}, expected ({3 * n},): "
                             "target, kp and kd of each driven joint")
        position, kp, kd = raw[:n].copy(), raw[n:2 * n].copy(), raw[2 * n:].copy()
        if np.any(kp < 0) or np.any(kd < 0) or not np.isfinite(raw).all():
            raise ValueError("the policy returned a negative or non-finite gain or target")
        self._last_action = position
        return JointTarget(position=position, kp=kp, kd=kd)


@register_controller("agile_loco")
def _build_agile(**kwargs) -> AgileLocoController:
    return AgileLocoController(**kwargs)
