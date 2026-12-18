# Architecture

**English** | [简体中文](./architecture.zh-CN.md)

![hiWBC architecture: hiAgent (talking to hiVLA over the network) calls hiRobot's Robot; make_robot puts hiWBC's WbcRobot in the stack as the wbc layer. WbcRobot turns commands (base velocity, motion clips, motion latents, Cartesian targets, base pose, skills) into references, runs the controller every tick (a thread on hardware, stepped in simulation), handles the start ramp, command timeout and faults, and passes direct joints such as hand fingers through. Controller.step runs observe, forward (an injected ONNX, TorchScript or remote model) and post-processing, and returns a JointTarget; hiwbc.load builds it from a controller/robot profile, with controllers/ and references/ (ClipPlayer, behaviors) underneath. An optional python -m hiwbc.serve runs the model forward on a workstation. WbcRobot sends PD targets for all joints to hiRobot's body driver, which talks to the real robot or MuJoCo; hiWBC uses hiRobot's register_layer, Action, Observation, DofMap, MotionClip and kinematics.](../assets/architecture.png)

The two halves of the quick start are the two halves of hiWBC. A controller
computes; it does not own the hardware. Whatever runs it reads the robot, calls
`Controller.step` and sends the returned joint targets. Usually that is
`WbcRobot`, the hiRobot layer hiWBC registers, so the stack keeps hiRobot's
safety gate and one source of truth for robot I/O.

`WbcRobot` sits in hiRobot's stack above the robot's assembly (body, hands,
cameras and audio, so it sees every joint) and its safety gate. It is itself a
`Robot`, so a caller above it needs no change: it sees new entries in
`action_modes` (`BASE_VELOCITY`, `MOTION_CLIP`, ...) and sends those instead of
joint targets. An agent in [hiAgent](https://github.com/humanoidintelligence/hiAgent)
reaches the robot through hiRobot's MCP server, never through hiWBC directly. Each tick the layer reads the robot, builds the
reference, calls `Controller.step` and sends PD targets through the safety gate
beneath it.

## Core concepts

| Concept | Responsibility |
| --- | --- |
| `ControllerState` | Proprioception read each tick: joint positions / velocities, base orientation (`[x, y, z, w]` quaternion), base angular velocity, optional base linear velocity. Joint vectors are in the controller's own joint order. |
| `Reference` / `ReferenceKind` | The command for this tick. `VELOCITY` carries `[vx, vy, wyaw]` in `value`, `MOTION_FRAMES` carries named reference-motion terms in `frames`, `LATENT` carries an opaque motion latent in `value`. |
| `JointTarget` | What a controller emits: a full-body PD position target, with optional per-joint `kp` / `kd` overrides. |
| `Controller` | Base class. `step` runs `observe` (build the policy input) → `forward` (run the model) → shared post-processing (EMA `action_beta` → clip → scale → `+ default_pos`). `accepts` declares which `ReferenceKind`s it handles. |
| `register_controller` / `make_controller` | Name-based registry; a config selects a controller by name without importing its module. |
| Profile (`hiwbc.load`) | `<controller>/<robot>`: a controller with the joint order, gains and scales its checkpoint was trained with, checkpoint loaded. Variants select among a policy's released checkpoints. |
| `load_onnx_runner` / `load_torchscript_runner` | Turn a checkpoint file into the `forward_fn` a controller takes. The only place torch or onnxruntime is imported. |
| `ClipPlayer` / behaviors | A motion clip turned into per-tick references; a motion trained into a checkpoint, started with `start_behavior`. |
| `WbcRobot` (`wbc` layer) | A hiRobot `Robot` that runs a controller on the robot underneath: hiRobot `Action`s in, PD targets out every tick, with start ramp, command timeout, faults and status. |
| Remote forward (`runtime="remote"`, `python -m hiwbc.serve`) | The controller is built on the robot and its model calls go to a forward service on a workstation; a call that misses its deadline repeats the last target, and repeated misses damp. |

## Repository structure

<details open>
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
│   │   ├── smooth_loco/  amo_loco/  microduck_loco/  beni_loco/  engineai_loco/  roboparty_loco/  agile_loco/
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
