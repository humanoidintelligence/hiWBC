# hiWBC: A Unified Whole-Body Control Layer for Humanoid Robots

**English** | [简体中文](./index.zh-CN.md) · [GitHub](https://github.com/humanoidintelligence/hiWBC) · [Changelog](../CHANGELOG.md)

hiWBC is the **whole-body control** layer for humanoid robots. It takes a
high-level command (a velocity, a reference motion or a motion latent) and the
robot's state, and returns balanced full-body joint targets at the control rate,
so the layers above never deal with balance or the vendor control loop.

- **One contract, many controllers**: locomotion policies, motion trackers and
  the SONIC behavior foundation model all run behind
  `(state, reference) -> joint targets`; swapping one for another changes no
  robot code.
- **Command-source agnostic**: a joystick velocity, frames from a motion player
  or VR teleoperation, or a motion latent from a VLA
  ([hiVLA](https://github.com/humanoidintelligence/hiVLA)) use the same
  contract.
- **A hiRobot layer**: with a `wbc` layer in its
  [hiRobot](https://github.com/humanoidintelligence/hiRobot) config, a robot takes
  base velocities, walk-to-pose goals, hand poses and motion clips instead of joint
  targets. It stands still when commands stop and damps on any fault.
- **Checked against the original deployments**: each controller reproduces the
  observation its policy was trained with, compared tick for tick in MuJoCo with
  RoboJuDo, NVIDIA's C++ SONIC deployment or the policy's own code.

![hiWBC architecture: hiAgent calls hiRobot's Robot; make_robot puts hiWBC's WbcRobot in the stack as the wbc layer. WbcRobot turns commands into references, runs the controller every tick and sends PD targets for all joints to hiRobot's body driver, which talks to the real robot or MuJoCo.](../assets/architecture.png)

> [!WARNING]
> **Status: early development.** APIs are unstable and subject to change.
>
> **Safety on real robots.** A robot under software control can injure people and
> damage itself. Read these docs carefully before running on hardware, and
> hiRobot's [setup guide](https://github.com/humanoidintelligence/hiRobot/tree/main/docs/setup)
> for your robot. This release has run in simulation only; only the policies
> [RoboJuDo](https://github.com/HansZ8/RoboJuDo) deploys have run on a real robot,
> earlier and through RoboJuDo ([Supported controllers](supported_controllers.md)).
> Debug in simulation until it works, then move to the real robot step by step:
> read-only first, then the robot hung on a gantry at low gains, with an e-stop
> within reach and nobody inside the robot's reach. The `wbc` layer's start ramp,
> stand on timeout and damping on faults ([guide](guides/robot.md)) do not
> replace the gantry and the e-stop.

## Install

The core needs numpy and hiRobot (pip installs hiRobot from PyPI);
extras add what a checkpoint needs:

```bash
pip install hiwbc               # extras: torch (TorchScript) · onnx (ONNX, e.g. SONIC), e.g. pip install 'hiwbc[onnx]'
# from source: git clone https://github.com/humanoidintelligence/hiWBC.git && pip install -e './hiWBC[onnx]'
python -m hiwbc.setup g1_sonic   # runtime + checkpoints from upstream; asks first (--yes skips); --check, --dry-run, --json
```

## Quick start

**Step a controller.** A controller is a pure step, so it runs without a robot,
here with a stub forward function instead of weights:

```python
import numpy as np
from hiwbc import ControllerState, Reference, ReferenceKind, make_controller

n = 12  # joints, in the policy's training order
ctrl = make_controller(
    "unitree_loco",
    num_actions=n,
    default_pos=np.zeros(n),
    forward_fn=lambda obs: np.zeros(n, dtype=np.float32),  # stands in for a checkpoint
)
state = ControllerState(
    dof_pos=np.zeros(n), dof_vel=np.zeros(n),
    base_quat=np.array([0.0, 0.0, 0.0, 1.0]),  # [x, y, z, w]
    base_ang_vel=np.zeros(3),
)
target = ctrl.step(state, Reference(kind=ReferenceKind.VELOCITY, value=np.array([0.5, 0.0, 0.0])))
target.position  # (12,) PD position target
```

With the checkpoints on disk, a profile builds the controller with its trained
values and checkpoint:

```python
import hiwbc

ctrl = hiwbc.load("unitree_loco/unitree_g1", checkpoint_dir="RoboJuDo/assets/models/g1")
```

**Run it as a hiRobot robot.** hiWBC ships `g1_sonic`, a hiRobot config of the
MuJoCo G1 standing free with SONIC as its `wbc` layer. It needs hiRobot's `sim`
extra, the `onnx` extra and the SONIC checkpoints under `~/.cache/hiwbc/sonic`
([SONIC guide](guides/sonic.md#1-get-the-checkpoints)):

```python
import numpy as np
from hirobot import Action, ControlMode, make_robot

robot = make_robot("g1_sonic")
robot.connect()
walk = Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.array([0.4, 0.0, 0.0]))
for _ in range(250):      # 5 s at 50 Hz; in simulation each send advances one tick
    robot.send_action(walk)
robot.hold()              # stand still
robot.disconnect()
```

The G1 walks about 1.5 m forward in 5 s, then stands still. With another config
name the same loop walks another robot (`g1_unitree_loco`, `engineai_t800_loco`,
`mondo_beni_loco`, ...); check `robot.base_velocity_limits` for its range.
[Getting started](guides/getting_started.md) goes on from here.

## Pages

| Page | What is in it |
| --- | --- |
| [Supported controllers](supported_controllers.md) | Every controller: policy, robots, observation, reference, verification status |
| [Guides](guides/README.md) | Step-by-step guides per controller family, from the checkpoint to the first control tick |
| [Getting started](guides/getting_started.md) | The control loop, joint order, forward functions, first power-on |
| [Velocity-command locomotion](guides/locomotion.md) | `unitree_loco`, `smooth_loco`, `amo_loco`, `engineai_loco`, `roboparty_loco`, `microduck_loco`, `beni_loco`, `agile_loco` |
| [Reference-motion tracking](guides/motion_tracking.md) | The `*_tracker`s, `supermimic`, `blinkmimic`, `anchor` |
| [SONIC](guides/sonic.md) | NVIDIA's behavior foundation model: tokens, motion frames, the locomotion planner |
| [Running as a hiRobot robot](guides/robot.md) | The `wbc` layer: commands, faults, status, remote inference |
| [Architecture](architecture.md) | Controllers, profiles, the `wbc` layer and how they fit with hiRobot |
| [API reference](api.md) | Every type, argument and observation term |
