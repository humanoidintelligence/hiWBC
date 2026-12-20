"""``unitree_loco`` on the Unitree Go2: robogauge's MoE-CTS velocity policies.

ONNX from ``robogauge/code`` (MIT, ``unitree_cpp_deploy/logs/rsl_rl/<run>/exported/
policy.onnx``, read at commit ``f116b00``), run on a real Go2 EDU by its authors:
``python -m hiwbc.setup unitree_go2_loco`` copies them into ``checkpoint_dir``
(default ``~/.cache/hiwbc/go2``, or set ``HIWBC_GO2_MODELS``) as ``<run>/policy.onnx``.
Everything else is the run's ``params/deploy.yaml``:

* 50 Hz, kp 20 / kd 0.5 on all 12 joints, target = 0.25 * action + default.
* Observation: base angular velocity x 0.25, projected gravity, command x (2, 2, 0.25),
  joint position - default, joint velocity x 0.05, last action; 5 frames each,
  term-major, oldest first. On reset every frame is the first observation
  (``ObservationTermCfg::reset`` in the deploy code), so ``history_fill="first"``.
* Joint order FL, FR, RL, RR x hip / thigh / calf (``joint_ids_map``
  [3,4,5,0,1,2,9,10,11,6,7,8] into the SDK's FR, FL, RR, RL); WbcRobot maps by name.
* The models have three outputs (``actions``, the MoE gate weights, a latent); the
  action is ``actions``.

Variants:

* ``default``: ``go2_moe_cts_expert_goal_137000_0.6745``, the deploy config's "best
  model" (trained vx +-2, vy +-1, wz +-2).
* ``fast``: ``go2_moe_cts_fast_flat_v4_fz_54k``, its "fast model" (vx -2..4.5, vy +-0.5).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ...controllers.unitree_loco import ObsScales, UnitreeLocoController
from ...registry import register_profile
from ...runtime import load_onnx_runner
from .._common import checkpoint

GO2_MODELS = os.environ.get("HIWBC_GO2_MODELS", "~/.cache/hiwbc/go2")

#: Policy joint order (IsaacLab): FL, FR, RL, RR, each hip / thigh / calf.
JOINT_NAMES = tuple(f"{leg}_{j}_joint" for leg in ("FL", "FR", "RL", "RR")
                    for j in ("hip", "thigh", "calf"))
#: deploy.yaml default_joint_pos (= the action offset), policy order.
DEFAULT_POS = (0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5)
PARAMS = {"with_gait": False, "history_length": 5, "history_fill": "first",
          "max_cmd": (1.0, 1.0, 1.0),   # the reference is in m/s, rad/s
          "obs_scales": ObsScales(dof_pos=1.0, dof_vel=0.05, ang_vel=0.25, command=(2.0, 2.0, 0.25)),
          "action_scale": 0.25, "action_clip": 100.0, "action_beta": 1.0}


@dataclass(frozen=True)
class Variant:
    run: str
    velocity_limits: tuple
    #: ``profile_info()["locomotion"]``: measured start hints (None: not measured).
    locomotion: dict | None = None

    @property
    def checkpoint(self) -> str:
        return f"{self.run}/policy.onnx"


# velocity_limits: each run's deploy.yaml command range, cut to hiRobot's
# unitree_go2_mujoco cap (safety.max_base_velocity [3.0, 1.0, 2.0], hiRobot 0.0.18).
# Every endpoint walked 5 s from standstill without falling, tracking 0.75-0.92 of the
# command (hiRobot's MuJoCo, 2026-12-19). Start hints: from standstill
# (stand 1 s, one axis 6 s), the larger of the two directions: vx 0.2 / -0.2, vy +0.2 /
# -0.15, wz +0.4 / -0.5; below that it stands (2026-12-19).
BEST = Variant("go2_moe_cts_expert_goal_137000_0.6745",
               velocity_limits=((-2.0, 2.0), (-1.0, 1.0), (-2.0, 2.0)),
               locomotion={"start_speed": {"vx": 0.2, "vy": 0.2, "wz": 0.5}, "turn_in_place": True})
FAST = Variant("go2_moe_cts_fast_flat_v4_fz_54k",
               velocity_limits=((-2.0, 3.0), (-0.5, 0.5), (-2.0, 2.0)))


def info(v: Variant, options: dict) -> dict:
    return {"joint_names": JOINT_NAMES, "velocity_limits": v.velocity_limits,
            "locomotion": v.locomotion, "files": [Path(options["checkpoint_dir"]).expanduser() / v.checkpoint]}


def build(v: Variant, options: dict) -> UnitreeLocoController:
    fn = load_onnx_runner(str(checkpoint(options["checkpoint_dir"], v.checkpoint)),
                          output_name="actions", num_threads=1)
    return UnitreeLocoController(
        num_actions=12, default_pos=DEFAULT_POS, forward_fn=fn, joint_names=JOINT_NAMES,
        kp=(20.0,) * 12, kd=(0.5,) * 12, velocity_limits=v.velocity_limits, **PARAMS)


register_profile(
    "unitree_loco/unitree_go2",
    build=build,
    variants={"default": BEST, "fast": FAST},
    default_options={"checkpoint_dir": GO2_MODELS},
    description="robogauge's Go2 MoE-CTS velocity policies (ONNX, proprioceptive)",
    info=info,
)
