# Supported controllers

**English** | [简体中文](./supported_controllers.zh-CN.md)

The built-in controllers are grouped by what they are commanded with. Each
one reproduces the observation layout its policy was trained with, following the
deployment code in [RoboJuDo](https://github.com/HansZ8/RoboJuDo). Observation
field order is safety-critical: a policy fed a reordered observation commands the
robot with garbage, so the tests pin every layout.

**Velocity-command locomotion** — `ReferenceKind.VELOCITY`, `value = [vx, vy, wyaw]`:

| Controller | Policy | Observation |
| --- | --- | --- |
| `unitree_loco` | [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) (gait) / [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) (`with_gait=False`); on the Go2, [robogauge](https://github.com/robogauge/code)'s MoE-CTS (simulation only from hiWBC) | ang vel, projected gravity, command, joint pos / vel, last action, gait-phase sin/cos |
| `smooth_loco` | [Smooth Humanoid Locomotion](https://github.com/zixuan417/smooth-humanoid-locomotion) | gait sin/cos, command, ang vel, roll / pitch, joint pos / vel, last action, privileged-latent slot, proprio history |
| `amo_loco` | [AMO](https://github.com/OpenTeleVision/AMO) | velocity plus base height and torso yaw / pitch / roll (`value` has 7 entries); an adapter MLP, a demo term, proprio history, and a second input of 25 proprio frames. Observes 23 G1 joints, drives 15 |
| `microduck_loco` | [Microduck](https://github.com/pollen-robotics/microduck) (Pollen Robotics' 15-joint duck; [ONNX](https://huggingface.co/pollen-robotics/microduck-policies)) | ang vel, projected gravity, joint pos / vel, last action, command plus optional head and body pose; layout of the robot's own `obs.rs` |
| `beni_loco` | [Open-Beni](https://github.com/Mondo-Robotics/Open-Beni) (Mondo Robotics' two-wheeled legged Beni; simulation only, the real robot balances itself) | body and head gyro, projected gravity, command `vx, wz`, joint pos / vel, last action, body pose and gimbal commands; a GRU at 100 Hz, wheels velocity-driven |
| `engineai_loco` | [engineai_rl_lab](https://github.com/engineai-robotics/engineai_rl_lab) (EngineAI's PM01 and T800 humanoids, AMP walk; deployed by EngineAI's native SDK `RlLabRunner`) | 15 frames each of joint pos / vel, last action, gyro and projected gravity (term-major, oldest first), then command `vx, vy, wz`; 1128 inputs, 23 joints, 100 Hz |
| `roboparty_loco` | [RoboParty](https://github.com/Roboparty) Roboto Origin (23 joints) and RP1 (28); [ONNX](https://github.com/Roboparty/roboparty_inference), GPL-3.0, fetched from upstream by `python -m hiwbc.setup` | ang vel, projected gravity, command, joint pos / vel, last action; 3 or 10 frames stacked (robolab's training layout) |
| `agile_loco` | [WBC-AGILE](https://github.com/nvidia-isaac/WBC-AGILE) (NVIDIA; Unitree H2, 31 joints; simulation only); the LEAPP bundle [`nvidia/agile_wbc_unitree_h2`](https://huggingface.co/nvidia/agile_wbc_unitree_h2), NVIDIA Open Model License | ang vel, base quaternion, command `vx, vy, wz`, all 31 joint pos / vel; the bundle's YAML gives the inputs and joint order, and the ONNX returns its 5-step histories, fed back each tick. Drives the legs and waist roll / pitch (14) with the bundle's kp / kd |

**Reference-motion tracking** — `ReferenceKind.MOTION_FRAMES`, terms in `frames`:

| Controller | Policy | Reference terms (`frames`) |
| --- | --- | --- |
| `asap_tracker` | [ASAP](https://github.com/LeCAR-Lab/ASAP) | none; the motion is baked into the checkpoint and advanced by an internal phase clock |
| `twist_tracker` | [TWIST](https://github.com/YanjieZe/TWIST) | `mimic_target` |
| `beyondmimic_tracker` | [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking) | `command`, `motion_anchor_ori_b`, plus `motion_anchor_pos_b` and `base_lin_vel` unless `without_state_estimator=True` |
| `protomotions_tracker` | [ProtoMotions](https://github.com/NVlabs/ProtoMotions) | `task_obs` |
| `kungfubot_tracker` | [KungfuBot / PBHC](https://github.com/TeleHuman/PBHC) | `anchor_ref_rot`, `next_step_ref_motion`, `future_motion_*`; the model takes three inputs, so `observe` returns a tuple |
| `supermimic` | SuperMimic, unofficial reproduction ([supermimic_deploy](https://github.com/KyrieYoung926/supermimic_deploy), Unitree G1) | `goal`: `(T, 68)` future goal frames from `goal_features`; `SuperMimicController.from_bundle(assets_dir)` loads the bundle's `config.json` and `policy.onnx` |
| `blinkmimic` | [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) (Unitree G1; `.pt`, or an `.onnx` export with one baked-in motion) | `goal`: `(10, 73)` next reference frames, and `ref_root_quat`; BlinkMimic publishes no weights, so you train the checkpoint |
| `blinkmimic` (`xmimic` variant) | [XMimic](https://github.com/nico-bohlinger/xmimic) (Unitree G1; `.npz`), a JAX rewrite of BlinkMimic | as `blinkmimic`; XMimic publishes no weights either |

**Universal motion token** — `ReferenceKind.LATENT` or `ReferenceKind.MOTION_FRAMES`:

| Controller | Policy | Reference |
| --- | --- | --- |
| `sonic` | [GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) (Unitree G1; `default`, `low_latency`, `sonic_v1_1`) | `LATENT`: a 64-d motion token, e.g. from a VLA. `MOTION_FRAMES`: future frames for the `g1`, `teleop` (VR 3-point) or `smpl` encoder mode, which the encoder turns into a token. `VELOCITY`: through NVIDIA's locomotion planner, optionally with hand targets |
| `anchor` | [Anchor 1](https://github.com/ArchonRobotics/anchor) (Unitree G1; variants `reference`, `reconstructed`; weights CC BY-NC 4.0, non-commercial) | `MOTION_FRAMES`: `sparse_pos` `(T, 5, 3)` and `sparse_quat` `(T, 5, 4)` (xyzw), world-frame poses of the pelvis, wrists and ankles; a joint-space `MotionClip` through FK. `LATENT`: a 64-d token, `reconstructed` variant only |

SONIC is two models: an encoder maps the reference to a motion token, and a
decoder maps the token plus 10 ticks of proprioception history to joint actions.
`sonic` follows the observation layout of NVIDIA's C++ deployment and the
`observation_config.yaml` of each released checkpoint. It returns the
deployment's per-joint PD gains with each target.
`SonicController.from_onnx(decoder_path, encoder_path)` loads the released ONNX
files (requires the `onnx` extra). To walk on a velocity command, the
`sonic/unitree_g1` profile adds the kinematic planner from the same release, as
NVIDIA's deployment does: the planner predicts lower-body motion from the
command and SONIC tracks it.

Anchor has the same encoder / decoder split, built from GEAR-SONIC. Its reference is
five points (pelvis, wrists, ankles), and its decoder also reads the tracking error
of those points. The `reference` variant feeds that error from the five-point
targets. The `reconstructed` variant reads it from the token alone, so only that
variant accepts a bare token (`LATENT`). Anchor's own deployment refuses a token
without targets in `reference` mode. The nine offline recordings in the Anchor
repository (Apache-2.0) come with the profile as behaviors.

The trackers consume reference terms for the current tick. `ClipPlayer`
(`hiwbc.references`) turns a hiRobot `MotionClip` into those terms for `sonic`,
`twist_tracker`, `supermimic` and `blinkmimic`; ASAP and BeyondMimic
checkpoints, and BlinkMimic's ONNX export, play the motion trained into them as
a behavior. `kungfubot_tracker` and
`protomotions_tracker` also take clips: their profiles compute the terms that
need forward kinematics (KungfuBot's key-body positions, H2H's imitation
observation) with hiRobot's kinematics.

`echo` is a dependency-free stub that accepts every reference kind and returns the
default pose. It exercises the contract end to end without a model.

The [guides](guides/README.md) show how to run each controller with its
released checkpoint: [getting started](guides/getting_started.md),
[locomotion](guides/locomotion.md),
[motion tracking](guides/motion_tracking.md), [SONIC](guides/sonic.md), and
[running a controller as a hiRobot robot](guides/robot.md).
Their parameters were checked tick for tick against RoboJuDo (SONIC: NVIDIA's
C++ deployment) in MuJoCo.
