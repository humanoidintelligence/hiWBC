"""What the EngineAI profiles share: the checkpoint directory and the profile builder."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ...controllers.engineai_loco import EngineAILocoController
from ...runtime import load_onnx_runner
from .._common import checkpoint

ENGINEAI_MODELS = os.environ.get("HIWBC_ENGINEAI_MODELS", "~/.cache/hiwbc/engineai")


@dataclass(frozen=True)
class Robot:
    """One robot's policy-side values (23 joints, the head excluded)."""

    joint_names: tuple[str, ...]
    default_pos: tuple[float, ...]
    action_scale: tuple[float, ...]
    kp: tuple[float, ...]
    kd: tuple[float, ...]


@dataclass(frozen=True)
class Variant:
    checkpoint: str
    #: Trained commands: vx 0.5..0.8 m/s, vy 0, wz +-0.6 rad/s, 10 % standing
    #: (flat_amp_env_cfg.py). Advertised: what walked 5 s per segment without a fall
    #: through WbcRobot on hiRobot's engineai_*_mujoco (vx 0, 0.5, 0.8; wz +-0.5 at
    #: vx 0.5). No lateral or backward walking. Turning needs forward speed: wz alone
    #: (vx 0) only twitches, ~0.03 rad/s.
    velocity_limits: tuple | None = ((0.0, 0.8), (0.0, 0.0), (-0.5, 0.5))
    #: ``profile_info()["locomotion"]``: measured start hints (None: not measured).
    locomotion: dict | None = None


def info(robot: Robot, v: Variant, options: dict) -> dict:
    return {"joint_names": robot.joint_names, "velocity_limits": v.velocity_limits,
            "locomotion": v.locomotion, "files": [Path(options["checkpoint_dir"]).expanduser() / v.checkpoint]}


def build(robot: Robot, v: Variant, options: dict) -> EngineAILocoController:
    fn = load_onnx_runner(str(checkpoint(options["checkpoint_dir"], v.checkpoint)))
    return EngineAILocoController(
        num_actions=len(robot.joint_names), default_pos=robot.default_pos, forward_fn=fn,
        action_scale=robot.action_scale, joint_names=robot.joint_names,
        kp=robot.kp, kd=robot.kd, velocity_limits=v.velocity_limits)
