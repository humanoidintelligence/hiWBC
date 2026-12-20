"""Shared by the ``roboparty_loco`` profiles: the variant record and its builder.

The policies are GPL-3.0 and hiWBC does not bundle them. ``python -m hiwbc.setup``
downloads them from ``Roboparty/roboparty_inference`` (commit ``49c7872``),
``robots/<robot>/models/``, into ``checkpoint_dir`` (default ``~/.cache/hiwbc/roboparty``, or set
``HIWBC_ROBOPARTY_MODELS``) as ``<robot>/<file>``, e.g. ``rpo/policy.onnx``.

Every value in a profile is from that robot's ``robots/<robot>/configs/<config>.yaml``
(the deploy config, which wins over the training config where they differ). Each
config lists its values in URDF order; its ``usd2urdf`` gives, for each policy index,
the URDF joint it drives, and ``policy_order`` applies it. Joint names are the MJCF's
(``rpo_description`` / ``rp1_description``, the same as the URDF's) without ``_joint``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ...controllers.roboparty_loco import RobopartyLocoController
from ...runtime import load_onnx_runner
from .._common import checkpoint

ROBOPARTY_MODELS = os.environ.get("HIWBC_ROBOPARTY_MODELS", "~/.cache/hiwbc/roboparty")


def policy_order(urdf_values, usd2urdf) -> tuple:
    """A URDF-order config list in the policy's order."""
    return tuple(urdf_values[j] for j in usd2urdf)


@dataclass(frozen=True)
class Variant:
    checkpoint: str
    #: Policy (IsaacLab ``joint_ordering``) order.
    joint_names: tuple[str, ...]
    #: Policy index -> URDF index (the config's ``usd2urdf``).
    usd2urdf: tuple[int, ...]
    urdf_default: tuple[float, ...]
    urdf_kp: tuple[float, ...]
    urdf_kd: tuple[float, ...]
    frame_stack: int
    stack_order: str
    #: The config's ``clip_cmd`` as (vx, vy, wz) (min, max); applied to the command.
    command_clip: tuple
    #: (vx, vy, wz) (min, max) in m/s and rad/s, tested in hiRobot's MuJoCo; not a clamp.
    velocity_limits: tuple | None = None
    #: ``profile_info()["locomotion"]``: measured start hints (None: not measured).
    locomotion: dict | None = None

    @property
    def default_pos(self) -> tuple:
        return policy_order(self.urdf_default, self.usd2urdf)

    @property
    def kp(self) -> tuple:
        return policy_order(self.urdf_kp, self.usd2urdf)

    @property
    def kd(self) -> tuple:
        return policy_order(self.urdf_kd, self.usd2urdf)


def info(v: Variant, options: dict) -> dict:
    return {"joint_names": v.joint_names, "velocity_limits": v.velocity_limits,
            "locomotion": v.locomotion, "files": [Path(options["checkpoint_dir"]).expanduser() / v.checkpoint]}


def build(v: Variant, options: dict) -> RobopartyLocoController:
    fn = load_onnx_runner(str(checkpoint(options["checkpoint_dir"], v.checkpoint)), num_threads=1)
    return RobopartyLocoController(
        num_actions=len(v.joint_names), default_pos=v.default_pos, forward_fn=fn,
        joint_names=v.joint_names, kp=v.kp, kd=v.kd, frame_stack=v.frame_stack,
        stack_order=v.stack_order, command_clip=v.command_clip,
        velocity_limits=v.velocity_limits)
