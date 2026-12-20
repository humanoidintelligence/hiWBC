# 👋 hiWBC: A Unified Whole-Body Control Layer for Humanoid Robots

<div align="center">

**Author:** [The Humanoid Intelligence Team](https://humanoidintelligence.github.io)

[OpenMOSS Group](https://openmoss.ai) / [Shanghai Innovation Institute](https://www.sii.edu.cn/) / [Fudan University](https://www.fudan.edu.cn/en/)

**English** | [简体中文](./README.zh-CN.md) · **Docs:** [Supported controllers](docs/supported_controllers.md) · [Guides](docs/guides/README.md) · [Architecture](docs/architecture.md) · [API reference](docs/api.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [PyPI](https://pypi.org/project/hiwbc/)

**Companions:** [hiRobot](https://github.com/humanoidintelligence/hiRobot) · [hiVLA](https://github.com/humanoidintelligence/hiVLA) · [hiTool](https://github.com/humanoidintelligence/hiTool) · [hiAgent](https://github.com/humanoidintelligence/hiAgent) · [hiUI](https://github.com/humanoidintelligence/hiUI)

<!-- controller-gallery:start -->

<table>
<tr><td colspan="5" align="center"><img src="assets/real/photo_1.png" width="172" height="104" alt="Humanoid robots performing whole-body motions (1)"><img src="assets/real/photo_2.png" width="172" height="104" alt="Humanoid robots performing whole-body motions (2)"><img src="assets/real/photo_3.png" width="165" height="104" alt="Humanoid robots performing whole-body motions (3)"><img src="assets/real/photo_4.png" width="157" height="104" alt="Humanoid robots performing whole-body motions (4)"><img src="assets/real/photo_5.png" width="92" height="104" alt="Humanoid robots performing whole-body motions (5)"></td></tr>
<tr><td align="center"><a href="docs/guides/locomotion.md#unitree_loco-unitree_rl_gym-gait"><img src="assets/controllers/unitree_loco.gif" width="130" alt="unitree_loco"></a><br><sub>unitree_loco</sub></td><td align="center"><a href="docs/guides/motion_tracking.md#asap_tracker"><img src="assets/controllers/asap_tracker.gif" width="130" alt="asap_tracker"></a><br><sub>asap_tracker</sub></td><td align="center"><a href="docs/guides/motion_tracking.md#beyondmimic_tracker"><img src="assets/controllers/beyondmimic_tracker.gif" width="130" alt="beyondmimic_tracker"></a><br><sub>beyondmimic_tracker</sub></td><td align="center"><a href="docs/guides/motion_tracking.md#twist_tracker"><img src="assets/controllers/twist_tracker.gif" width="130" alt="twist_tracker"></a><br><sub>twist_tracker</sub></td><td align="center"><a href="docs/guides/motion_tracking.md#kungfubot_tracker"><img src="assets/controllers/kungfubot_tracker.gif" width="130" alt="kungfubot_tracker"></a><br><sub>kungfubot_tracker</sub></td></tr>
<tr><td align="center"><a href="docs/guides/sonic.md#4-track-a-reference-motion-joint-mode"><img src="assets/controllers/sonic.gif" width="130" alt="sonic"></a><br><sub>sonic</sub></td><td align="center"><a href="docs/guides/motion_tracking.md#supermimic"><img src="assets/controllers/supermimic.gif" width="130" alt="supermimic"></a><br><sub>supermimic</sub></td><td align="center"><a href="docs/guides/motion_tracking.md#blinkmimic"><img src="assets/controllers/blinkmimic.gif" width="130" alt="blinkmimic"></a><br><sub>blinkmimic</sub></td><td align="center"><a href="docs/guides/motion_tracking.md#xmimic"><img src="assets/controllers/xmimic.gif" width="130" alt="xmimic"></a><br><sub>xmimic</sub></td><td align="center"><a href="docs/guides/motion_tracking.md#anchor"><img src="assets/controllers/anchor.gif" width="130" alt="anchor"></a><br><sub>anchor</sub></td></tr>
<tr><td align="center"><a href="docs/guides/locomotion.md#engineai_loco"><img src="assets/controllers/engineai_loco.gif" width="130" alt="engineai_loco"></a><br><sub>engineai_loco</sub></td><td align="center"><a href="docs/guides/locomotion.md#unitree_loco-unitree-go2"><img src="assets/controllers/unitree_go2_loco.gif" width="130" alt="unitree_go2_loco"></a><br><sub>unitree_go2_loco</sub></td><td align="center"><a href="docs/guides/locomotion.md#microduck_loco"><img src="assets/controllers/microduck_loco.gif" width="130" alt="microduck_loco"></a><br><sub>microduck_loco</sub></td><td align="center"><a href="docs/guides/locomotion.md#beni_loco"><img src="assets/controllers/beni_loco.gif" width="130" alt="beni_loco"></a><br><sub>beni_loco</sub></td><td align="center"><a href="docs/supported_controllers.md"><img src="assets/controllers/more.png" width="130" alt="See all →"></a><br><sub><a href="docs/supported_controllers.md">See all →</a></sub></td></tr>
</table>

<!-- controller-gallery:end -->

</div>

<!-- toc -->

<details>
<summary><b>Contents</b></summary>

- [Introduction](#introduction)
- [Architecture](#architecture)
- [Unified Interface](#unified-interface)
- [Supported controllers](#supported-controllers)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Next steps](#next-steps)
- [Contact](#contact)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

</details>

<!-- /toc -->

## Introduction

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
- **Detailed docs**: a guide per controller family covers checkpoint loading,
  joint order, trained values, gains, first power-on and common pitfalls.
- **Decoupled by design**: one folder per controller, one profile per
  `<controller>/<robot>` and an injected model forward, so tests need no weights
  and a new controller changes neither the layer nor hiRobot.

> [!WARNING]
> **Status — early development.** APIs are unstable and subject to change.
>
> **Safety on real robots.** A robot under software control can injure people and
> damage itself. Read this repository carefully before running it on hardware,
> and hiRobot's [setup guide](https://github.com/humanoidintelligence/hiRobot/tree/main/docs/setup)
> for your robot. This release has run in simulation only; only the policies
> [RoboJuDo](https://github.com/HansZ8/RoboJuDo) deploys have run on a real robot,
> earlier and through RoboJuDo ([Supported controllers](#supported-controllers)).
> Debug in simulation until it works, then move to the real robot step by step:
> read-only first, then the robot hung on a gantry at low gains, with an e-stop
> within reach and nobody inside the robot's reach. The `wbc` layer's start ramp,
> stand on timeout and damping on faults ([guide](docs/guides/robot.md)) do not
> replace the gantry and the e-stop.

## Architecture

![hiWBC architecture: hiAgent (talking to hiVLA over the network) calls hiRobot's Robot; make_robot puts hiWBC's WbcRobot in the stack as the wbc layer. WbcRobot turns commands (base velocity, motion clips, motion latents, Cartesian targets, base pose, skills) into references, runs the controller every tick (a thread on hardware, stepped in simulation), handles the start ramp, command timeout and faults, and passes direct joints such as hand fingers through. Controller.step runs observe, forward (an injected ONNX, TorchScript or remote model) and post-processing, and returns a JointTarget; hiwbc.load builds it from a controller/robot profile, with controllers/ and references/ (ClipPlayer, behaviors) underneath. An optional python -m hiwbc.serve runs the model forward on a workstation. WbcRobot sends PD targets for all joints to hiRobot's body driver, which talks to the real robot or MuJoCo; hiWBC uses hiRobot's register_layer, Action, Observation, DofMap, MotionClip and kinematics.](assets/architecture.png)

A controller computes `(state, reference) -> joint targets` and owns no hardware.
`WbcRobot`, the `wbc` layer hiWBC registers with hiRobot, runs it every tick on
the robot underneath and sends the targets through hiRobot's safety gate. See
[Architecture](docs/architecture.md) for the core concepts.

## Unified Interface

The layer above sees a robot with a `wbc` layer as a plain hiRobot `Robot`: it
sends high-level commands and never touches joint targets or policy inputs.
Switching robots changes only the config name.

| Piece | What it is |
| --- | --- |
| `make_robot("<config>")` (hiRobot) | Opens a robot whose config has a `wbc` layer: a shipped one (`hiwbc.robot_configs()`: `g1_sonic`, `g1_sonic_dex3`, `g1_unitree_loco`, `engineai_pm01_loco`, ...) or yours with `layers: [{type: wbc, profile: <controller>/<robot>}]` |
| [`WbcRobot(inner, profile)`](docs/api.md#wbcrobot-the-hirobot-layer) | The `wbc` layer around any hiRobot robot; `action_modes`, `base_velocity_limits`, `direct_joints`, `send_action`, `hold`, `get_status`, `reset` |
| [Commands](docs/guides/robot.md#3-commands) (`Action.mode`) | `BASE_VELOCITY` (`base_velocity` `[vx, vy, wz]`), `BASE_POSE` (`base_target` `[x, y, yaw]`), `CARTESIAN` (`ee_targets` hand poses), `MOTION_LATENT` (`latent`), `MOTION_CLIP` (`motion`, a `MotionClip`); `action_modes` lists what the controller takes |
| Layer skills | `list_layer_skills()`, `run_layer_skill(name)`, `stop_layer_skill()`: `stand` and the motions baked into a checkpoint |
| [`hiwbc.load("<controller>/<robot>")`](docs/api.md#profiles), `profile_info` | Builds a controller with its trained values and checkpoint; `profile_info` describes it without loading |
| [`Controller.step(state, reference)`](docs/api.md#controller) | The contract under the layer: `ControllerState`, `Reference` → `JointTarget` |
| [`python -m hiwbc.serve`](docs/guides/robot.md#8-remote-inference) | Runs the model forward on a workstation (`runtime: remote`) |

## Supported controllers

| Robots | Controllers (shipped config: `vx` / `vy` / `wz` range) | Verified |
| --- | --- | --- |
| Unitree G1 | `sonic` (`g1_sonic`: -0.8..1.0 / -0.5..0.5 / -1.0..1.0), `unitree_loco` (`g1_unitree_loco`: the same, normalized), `smooth_loco`, `amo_loco`, `asap_tracker`, `twist_tracker`, `beyondmimic_tracker`, `protomotions_tracker`, `kungfubot_tracker`, `supermimic`, `blinkmimic` / `xmimic`, `anchor` | sim; real for the RoboJuDo ones |
| Other humanoids | `engineai_loco`: PM01 (`engineai_pm01_loco`: 0.4..0.8 / 0 / -0.5..0.5), T800 (`engineai_t800_loco`: 0..0.8 / 0 / -0.5..0.5); `roboparty_loco`: Roboto Origin (`roboparty_rpo_loco`: -0.3..0.6 / -0.3..0.3 / -0.8..0.8), RP1 (`roboparty_rp1_loco`: -0.3..0.5 / -0.3..0.3 / -0.8..0.8); `agile_loco`: Unitree H2 (`unitree_h2_agile_loco`: -0.5..0.5 / -0.5..0.5 / -1.0..1.0) | sim |
| Quadrupeds | `unitree_loco`: Unitree Go2 (`unitree_go2_loco`: -1.0..1.0 / -0.5..0.5 / -1.5..1.5; needs hiRobot's Go2 support) | sim |
| Small and wheeled robots | `beni_loco`: Mondo Beni (`mondo_beni_loco`: -1.5..1.5 / 0 / -3.0..3.0); `microduck_loco`: Pollen Microduck (`pollen_microduck_loco`: no range) | sim |

Ranges (m/s, rad/s) are each profile's `velocity_limits`; "real for the RoboJuDo
ones" means `unitree_loco`, `smooth_loco`, `amo_loco` and the five `*_tracker`s ran
on a real G1 earlier, through RoboJuDo rather than hiWBC. Policies, observations and
references: [Supported controllers](docs/supported_controllers.md).

## Repository structure

<details>
<summary><b>Show the tree</b></summary>

```
hiWBC/
├── src/hiwbc/
│   ├── types.py             # ControllerState / Reference (+ ReferenceKind) / JointTarget / BehaviorSpec
│   ├── controller.py        # Controller contract: observe → forward → post-process
│   ├── registry.py          # controllers by name; profiles: hiwbc.load("<controller>/<robot>")
│   ├── runtime.py           # load_onnx_runner / load_torchscript_runner (checkpoint -> forward_fn)
│   ├── robot.py             # WbcRobot: the hiRobot "wbc" layer
│   ├── plugin.py            # hirobot.drivers entry point: register_layer("wbc")
│   ├── remote.py            # remote model forward: RemoteFn, make_remote, wire format
│   ├── serve.py             # python -m hiwbc.serve: the forward service
│   ├── math_utils.py        # quaternion / projected-gravity helpers (pure numpy)
│   ├── references/          # ClipPlayer: MotionClip -> per-tick reference (resample, heading, windows)
│   ├── controllers/         # robot-agnostic code, one folder per controller (its registered name)
│   │   ├── _tracker.py      # shared base of the four *_tracker controllers
│   │   ├── echo/            # dependency-free stub: holds the default pose
│   │   ├── unitree_loco/    # controller_unitree_loco.py: velocity-command locomotion
│   │   ├── smooth_loco/  amo_loco/  microduck_loco/  beni_loco/  engineai_loco/  roboparty_loco/
│   │   ├── asap_tracker/  twist_tracker/  beyondmimic_tracker/  protomotions_tracker/  kungfubot_tracker/
│   │   ├── supermimic/  blinkmimic/  manager_policy/   # manager_policy: experimental, undocumented
│   │   ├── anchor/          # controller_anchor.py: five-point targets → token → decoder
│   │   └── sonic/           # controller_sonic.py (encoder → token → decoder) + planner_sonic.py
│   └── configs/             # everything bound to a robot, shipped with the package
│       ├── <controller>/<robot>.py  # profiles: trained values + checkpoint loading (hiwbc.load)
│       │                    #   e.g. sonic/unitree_g1.py: SONIC_G1 (joint order / gains / action scale)
│       └── robots/*.yaml    # hiRobot configs with a wbc layer (hiwbc.robot_configs(), make_robot("g1_sonic"))
├── tests/                   # pytest suite; policies are stubbed, no GPU or weights needed
├── examples/                # programs and robot configs to copy from (not in the installed package)
├── docs/
│   ├── supported_controllers.md  # each controller: policy, observation, reference
│   ├── architecture.md      # the stack, core concepts and this tree
│   ├── guides/              # step-by-step guides with full examples, per controller family
│   └── api.md               # public API reference (api.zh-CN.md: Chinese)
├── assets/                  # README and docs images; controllers/: GIFs, hiui/: screenshots
└── CHANGELOG.md             # changes in each release (CHANGELOG.zh-CN.md: Chinese)
```

</details>

## Quick start

**Setup.** The core needs numpy and hiRobot (pip installs it from
PyPI); extras add what a checkpoint needs:

```bash
pip install hiwbc               # extras: torch (TorchScript) · onnx (ONNX, e.g. SONIC), e.g. pip install 'hiwbc[onnx]'
# from source: git clone https://github.com/humanoidintelligence/hiWBC.git && pip install -e './hiWBC[onnx]'
python -m hiwbc.setup g1_sonic   # runtime + checkpoints from upstream; asks first (--yes skips); --check, --dry-run, --json
```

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
([SONIC guide](docs/guides/sonic.md#1-get-the-checkpoints)):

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
`mondo_beni_loco`, `unitree_go2_loco`, ...); check `robot.base_velocity_limits` for its range. On a
real robot the layer runs its own control thread and stands still 0.5 s after the
last command.

These snippets, plus a remote-inference config and a BlinkMimic config, are runnable
files in [`examples/`](examples/README.md).

**Watch it in a browser.** [hiUI](https://github.com/humanoidintelligence/hiUI),
the web UI of the hi stack, shows a robot with a `wbc` layer and walks it from the
keyboard; its commands go through the same lease and safety gate as your code.
Install it in the environment that has hiWBC (its README covers remote access):

```bash
git clone https://github.com/humanoidintelligence/hiUI.git && cd hiUI
pip install -e '.[camera]'
hiui --config g1_sonic                # opens http://127.0.0.1:8600/
```

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/hiui/overview-en-dark.png"><img src="assets/hiui/overview-en-light.png" alt="hiUI home page on the simulated G1 with SONIC: 3D model, base attitude and joints, head camera, walk controls"></picture>

## Next steps

| To | Read |
|---|---|
| See the contract: `Controller`, `ControllerState`, `Reference`, `JointTarget` and every call | [API reference](docs/api.md#top-level-package) |
| Wire up a released policy: joint order, forward functions, gains, first power-on | [Guides](docs/guides/README.md), [Getting started](docs/guides/getting_started.md) |
| Run a controller as a hiRobot robot: modes, faults, status, remote inference | [Running as a hiRobot robot](docs/guides/robot.md) |
| Run on a real robot | [Running as a hiRobot robot](docs/guides/robot.md#2-time-simulation-and-real-robot), [Getting started](docs/guides/getting_started.md#7-first-power-on) |
| Add a controller, profile or checkpoint | [Writing a controller](docs/api.md#writing-a-controller), [Contributing](CONTRIBUTING.md) |

## Contact

- [Peng Li](https://artpli.github.io): pengli.ds [at] gmail.com
- [Xipeng Qiu](https://xpqiu.github.io): xpqiu [at] fudan.edu.cn

## Citation

If you use hiWBC in your research, please cite it together with RoboJuDo.
hiWBC builds on RoboJuDo: most built-in controllers follow its deployment code
and were checked against it tick for tick in MuJoCo.

```bibtex
@misc{hiwbc,
  title  = {hiWBC: A Unified Whole-Body Control Layer for Humanoid Robots},
  author = {Li, Peng and Zhuang, Zihan and Zhang, Yifei and Dong, Yi and Gui, Tao and Qiu, Xipeng},
  year   = {2026},
  url    = {https://github.com/humanoidintelligence/hiWBC}
}

@misc{RoboJuDo,
  title  = {A plug-and-play deploy framework for robots. Just deploy, just do.},
  author = {Zhuang, Zihan and Dong, Yi and Li, Peng},
  year   = {2025},
  url    = {https://github.com/HansZ8/RoboJuDo}
}
```

## Acknowledgements

The observation layouts of the built-in controllers follow
[RoboJuDo](https://github.com/HansZ8/RoboJuDo)'s deployment code for each policy.
The `sonic` controller follows the C++ deployment in NVIDIA's
[GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl)
(Apache-2.0). hiWBC ships no SONIC weights; the released checkpoints are under
the NVIDIA Open Model License. The `supermimic` controller follows the
inference code of [supermimic_deploy](https://github.com/KyrieYoung926/supermimic_deploy)
(MIT); hiWBC ships no SuperMimic weights either. The `anchor` controller follows the
deployment in [Anchor](https://github.com/ArchonRobotics/anchor) (Apache-2.0) by
Archon Robotics; hiWBC ships no Anchor weights, which are CC BY-NC 4.0
(non-commercial use only). The `blinkmimic` controller
follows the policy code of [BlinkMimic](https://github.com/fuyichen0725/blinkmimic)
(MIT); its `xmimic` variant follows [XMimic](https://github.com/nico-bohlinger/xmimic)
(MIT; Bohlinger and Peters, "XMimic and XSoma: Learning Humanoid Motion Tracking
and Locomotion in Under a Minute", [arXiv:2611.20452](https://arxiv.org/abs/2611.20452)).
Neither publishes weights, and policies trained on LAFAN1 (CC BY-NC-ND 4.0) are for
non-commercial use only. The policies themselves come
from the projects linked in [Supported controllers](docs/supported_controllers.md).

## License

[Apache License 2.0](LICENSE). See [LICENSE](LICENSE) for the full terms.

