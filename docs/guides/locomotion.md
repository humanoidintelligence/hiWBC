# Velocity-command locomotion

English | [简体中文](./locomotion.zh-CN.md)

Controllers that walk the robot from a joystick-style command:
`ReferenceKind.VELOCITY`, `value = [vx, vy, wyaw]` (AMO: plus height and
torso orientation). Read [Getting started](getting_started.md) first for the
control loop, joint mapping and first power-on.

| Controller | Policy | G1 checkpoint (RoboJuDo `assets/models/g1/`) | Joints driven |
|---|---|---|---|
| `unitree_loco` | [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) | `unitree/policy_lstm_1.pt` | 12 legs |
| `unitree_loco` (`with_gait=False`) | [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) | `unitree/policy_wo_gait.pt` | 29 (IsaacLab order) |
| `smooth_loco` | [Smooth Humanoid Locomotion](https://github.com/zixuan417/smooth-humanoid-locomotion) | `smooth/for_test-2000-jit.pt` | 21 |
| `amo_loco` | [AMO](https://github.com/OpenTeleVision/AMO) | `amo/amo_jit.pt` + `adapter_jit.pt` + `adapter_norm_stats.pt` | 15 driven, 23 observed |
| `microduck_loco` | [Microduck](https://github.com/pollen-robotics/microduck) (Pollen Robotics, not G1) | `velstand.onnx` from [microduck-policies](https://huggingface.co/pollen-robotics/microduck-policies) | 14 of the duck's 15 |
| `beni_loco` | [Open-Beni](https://github.com/Mondo-Robotics/Open-Beni) (Mondo Robotics' Beni, not G1; simulation only) | `policy.onnx` from Open-Beni's `assets/models/` | 7 of Beni's 8 |
| `roboparty_loco` | [RoboParty](https://github.com/Roboparty) Roboto Origin and RP1 (not G1) | `policy.onnx` from [roboparty_inference](https://github.com/Roboparty/roboparty_inference) (GPL-3.0; `python -m hiwbc.setup` fetches it from upstream) | all 23 (RPO) / 28 (RP1) |
| `agile_loco` | [WBC-AGILE](https://github.com/nvidia-isaac/WBC-AGILE) (NVIDIA; Unitree H2, not G1; simulation only) | the LEAPP bundle [`nvidia/agile_wbc_unitree_h2`](https://huggingface.co/nvidia/agile_wbc_unitree_h2) | 14 of the H2's 31 |
| `unitree_loco` (Go2) | [robogauge](https://github.com/robogauge/code) MoE-CTS (Unitree Go2, not G1; simulation only from hiWBC) | `policy.onnx` from robogauge's `unitree_cpp_deploy/logs/rsl_rl/` (`python -m hiwbc.setup` fetches it) | all 12 |

All run at 50 Hz except `beni_loco` (100 Hz). Joint names below drop the `_joint` suffix.

To walk one of the shipped robot configs in MuJoCo on a velocity command, run
[`examples/sim_walk.py`](../../examples/sim_walk.py) (`--list` shows the configs and what each needs).

## Joint orders

**12-DoF legs** (`unitree_loco`, and the first 12 of every order below except
IsaacLab):

```
left_hip_pitch, left_hip_roll, left_hip_yaw, left_knee, left_ankle_pitch, left_ankle_roll,
right_hip_pitch, right_hip_roll, right_hip_yaw, right_knee, right_ankle_pitch, right_ankle_roll
```

**21-DoF** (`smooth_loco`): the 12 legs, then
`waist_yaw, left_shoulder_pitch, left_shoulder_roll, left_shoulder_yaw, left_elbow,
right_shoulder_pitch, right_shoulder_roll, right_shoulder_yaw, right_elbow`.

**23-DoF** (`amo_loco` observation): the 12 legs, then
`waist_yaw, waist_roll, waist_pitch`, then the 8 arm joints (shoulder pitch / roll /
yaw, elbow; left then right). AMO drives the first 15 (legs + waist).

**29-DoF IsaacLab order** (`unitree_loco` with `with_gait=False`): joints
interleaved left / right / waist:

```
left_hip_pitch, right_hip_pitch, waist_yaw, left_hip_roll, right_hip_roll, waist_roll,
left_hip_yaw, right_hip_yaw, waist_pitch, left_knee, right_knee,
left_shoulder_pitch, right_shoulder_pitch, left_ankle_pitch, right_ankle_pitch,
left_shoulder_roll, right_shoulder_roll, left_ankle_roll, right_ankle_roll,
left_shoulder_yaw, right_shoulder_yaw, left_elbow, right_elbow,
left_wrist_roll, right_wrist_roll, left_wrist_pitch, right_wrist_pitch,
left_wrist_yaw, right_wrist_yaw
```

## `unitree_loco`: unitree_rl_gym (gait)

```python
import numpy as np
import torch
from hiwbc import ControllerState, Reference, ReferenceKind, make_controller

LEG_DEFAULT = [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0] * 2
KP = [100, 100, 100, 150, 40, 40] * 2          # set on the robot side
KD = [2, 2, 2, 4, 2, 2] * 2

model = torch.jit.load("assets/models/g1/unitree/policy_lstm_1.pt", map_location="cpu")

@torch.no_grad()
def forward_fn(obs):
    return model(torch.from_numpy(obs)[None]).numpy().squeeze()

ctrl = make_controller(
    "unitree_loco",
    num_actions=12,
    default_pos=LEG_DEFAULT,
    forward_fn=forward_fn,
    # defaults match RoboJuDo's G1 config: cycle_time=0.8, max_cmd=(0.8, 0.5, 1.57),
    # obs scales ang_vel 0.25 / dof_vel 0.05 / command (2, 2, 0.25),
    # action_scale=0.25, action_beta=0.8
)
ctrl.reset()

ref = Reference(ReferenceKind.VELOCITY, value=np.array([0.5, 0.0, 0.0]))
target = ctrl.step(state, ref)   # state: 12 leg joints, see Getting started
```

**The command is normalized.** `value` is in `[-1, 1]` per axis and the
controller multiplies it by `max_cmd`, so `[0.5, 0, 0]` asks for
`0.5 * 0.8 = 0.4 m/s` forward. Positive is forward, left and counter-clockwise.
To command in physical units, divide by `max_cmd` first.

The gait clock (`phase = t / (50 * 0.8)`) runs from `reset()` whether or not
the robot is moving. `policy_lstm_1.pt` is recurrent: its hidden state lives in
the model object, so load one model per controller. `ctrl.reset()` restores it
to its as-loaded state (`load_torchscript_runner` snapshots the buffers).

The arms and waist are not driven: hold them at a fixed pose with your own PD
gains.

## `unitree_loco`: unitree_rl_lab (`with_gait=False`)

The unitree_rl_lab policy drives all 29 joints in IsaacLab order, has no gait
clock, and takes a 5-tick history.

```python
from hiwbc.controllers.unitree_loco import ObsScales

G1_29_DEFAULT = [  # IsaacLab order
    -0.1, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.3, 0.3, 0.3, -0.2, -0.2,
    0.25, -0.25, 0.0, 0.0, 0.0, 0.0, 0.97, 0.97, 0.15, -0.15, 0.0, 0.0, 0.0, 0.0,
]

ctrl = make_controller(
    "unitree_loco",
    num_actions=29,
    default_pos=G1_29_DEFAULT,
    forward_fn=forward_fn,               # wraps policy_wo_gait.pt
    with_gait=False,
    history_length=5,
    gravity_scale=1.0,
    obs_scales=ObsScales(ang_vel=0.2, dof_vel=0.05, command=(1.0, 1.0, 1.0)),
    action_beta=1.0,                     # this policy is trained without EMA
)
```

The observation is the 6 terms (ang vel, gravity, command, joint pos, joint
vel, last action), each kept for 5 ticks: `5 * (9 + 3 * 29) = 480` values. The
history is term-major and includes the current tick, so the first tick after
`reset()` sees four zero frames, then the current one. With `history_fill="first"`
(the Go2 profile) it sees the current frame five times instead. The command is still
normalized and multiplied by `max_cmd`.

## `smooth_loco`

```python
from hiwbc.controllers.smooth_loco import SmoothObsScales

SMOOTH_DEFAULT = [-0.4, 0.0, 0.0, 0.8, -0.35, 0.0] * 2 + [0.0] * 9   # 21-DoF order

ctrl = make_controller(
    "smooth_loco",
    num_actions=21,
    default_pos=SMOOTH_DEFAULT,
    forward_fn=forward_fn,               # wraps for_test-2000-jit.pt
    cycle_time=0.64,
    n_priv_latent=50,                    # 4 + 1 + 2 * 21 + 3, zero-filled
    history_length=10,
    obs_scales=SmoothObsScales(ang_vel=0.25, dof_vel=0.05),
    action_scale=0.5,
    action_clip=10.0,
    action_beta=0.8,
)
```

The observation is the current proprio block (`10 + 3 * 21 = 73`), the 50-zero
privileged slot, and the previous 10 blocks, oldest first:
`73 + 50 + 730 = 853` values.

The command enters unscaled. RoboJuDo's G1 config maps the joystick to these
ranges (stick minimum / neutral / maximum); reproduce them to command what the
policy was trained on:

| `value` index | Stick | Range |
|---|---|---|
| 0 | left Y | -1.5 / **-0.5** / 0.5 |
| 1 | left X | 0.25 / 0.0 / -0.25 |
| 2 | right X | 0.5 / **-0.5** / -1.5 |

The neutral command is `[-0.5, 0.0, -0.5]`, not zero. In the lockstep check this
checkpoint (`for_test-2000`) fell after about 7 s of scripted walking, the same
way under RoboJuDo alone; treat it as a test checkpoint.

## `amo_loco`

AMO commands the lower body by velocity and the upper body by height and torso
orientation. An adapter MLP turns that command plus the arm joint angles into
part of the observation, and the policy takes a second input, the last 25
proprio frames.

```python
from hiwbc import make_controller
from hiwbc.controllers.amo_loco import load_amo_runners

AMO_OBS_DEFAULT = (
    [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0] * 2         # legs
    + [0.0, 0.0, 0.0]                            # waist yaw / roll / pitch
    + [0.5, 0.0, 0.2, 0.3, 0.5, 0.0, -0.2, 0.3]  # arms
)

ctrl = make_controller(
    "amo_loco",
    num_actions=15,
    default_pos=AMO_OBS_DEFAULT[:15],
    obs_default_pos=AMO_OBS_DEFAULT,
    default_command=[0.0, 0.0, 0.0, 0.75, 0.0, 0.0, 0.0],
    **load_amo_runners(
        "assets/models/g1/amo/amo_jit.pt",
        "assets/models/g1/amo/adapter_jit.pt",
        "assets/models/g1/amo/adapter_norm_stats.pt",
    ),
)
ctrl.reset()
```

`load_amo_runners` needs the `torch` extra. It returns the `forward_fn`,
`adapter_fn` and adapter normalization stats, and patches the CUDA device
constants baked into the released TorchScript file when running on CPU.

`state.dof_pos` / `dof_vel` carry all 23 observed joints. `target.position`
covers the 15 driven joints; the arms are not driven by AMO. Hold them at a pose
of your choice: their measured angles go into the observation, so the policy
balances for them.

The command has 7 entries (or 3, with the last 4 taken from
`default_command`):

| Index | Meaning | RoboJuDo joystick range (min / neutral / max) |
|---|---|---|
| 0 | linear velocity, from left stick Y | -1.0 / 0.0 / 1.0 |
| 1 | yaw command; the yaw term is `dyaw = -value[1]` | 0.2 / 0.0 / -0.2 (right stick X) |
| 2 | linear velocity, from left stick X | 0.8 / 0.0 / -0.8 |
| 3 | base height, m | 0.75 at rest; RoboJuDo allows 0.3 to 0.9 |
| 4, 5, 6 | torso yaw, pitch, roll, rad | 0 at rest |

RoboJuDo's config labels index 0 `vel_y` and index 2 `vel_x`; confirm the axis
directions in simulation before using them on hardware.

```python
# walk, then crouch to 0.6 m while pitching the torso forward
walk   = Reference(ReferenceKind.VELOCITY, value=np.array([0.0, 0.0, 0.4]))
crouch = Reference(ReferenceKind.VELOCITY,
                   value=np.array([0.0, 0.0, 0.0, 0.6, 0.0, 0.3, 0.0]))
```

When all three velocity entries are below 0.1 the gait clock locks both feet in
phase (standing); above that it switches them to antiphase. The lockstep check
covered standing, walking, turning, sidestepping, a crouch to 0.6 m with torso
pitch, and torso yaw / roll, for 24 s without a fall.

Two behaviours are copied from RoboJuDo as-is, because they are what the
checkpoint runs with: the joint velocities in the observation are not masked
(RoboJuDo computes an ankle / waist mask but does not apply it), and the height
entry in the demo observation is `0.75 + value[3]`.

## `microduck_loco`

[Pollen Robotics' Microduck](https://github.com/pollen-robotics/microduck), a
0.25 m, 15-joint bipedal duck on Dynamixel XL330 servos. The profile runs the
ONNX policies the robot ships with
([microduck-policies](https://huggingface.co/pollen-robotics/microduck-policies),
Apache-2.0); download them into `~/.cache/hiwbc/microduck/` or set
`HIWBC_MICRODUCK_MODELS`. hiRobot's `pollen_microduck_mujoco` needs the
Microduck MJCF from Pollen's `microduck_rl`: `hirobot assets fetch pollen_microduck`
downloads it.

```python
import hiwbc
from hirobot import make_robot
from hiwbc.robot import WbcRobot

ctrl = hiwbc.load("microduck_loco/pollen_microduck")        # velstand.onnx
robot = WbcRobot(make_robot("pollen_microduck_mujoco"), "microduck_loco/pollen_microduck")
# or the shipped config, which wraps the same:
robot = make_robot("pollen_microduck_loco")
```

| Variant | File | Behavior |
|---|---|---|
| `default` | `velstand.onnx` | walks, stands at a zero command, gets up after a fall |
| `walking` | `alpha_walking.onnx` | walks only |
| `stand` | `alpha_stand.onnx` | stands only |

The observation is the 61-value layout of the robot's own daemon
(`duck-control/src/obs.rs`), unscaled and without history or gait phase:

| Index | Term | Width |
|---|---|---|
| 0 | `base_ang_vel` | 3 |
| 3 | projected gravity | 3 |
| 6 | `dof_pos - default_pos` | 14 |
| 20 | `dof_vel` | 14 |
| 34 | last action (raw) | 14 |
| 48 | `value` (`vx, vy, wz`) | 3 |
| 51 | `extra["head_pose"]`: neck pitch, head pitch / yaw / roll offsets, rad | 4 |
| 55 | body `0, 0, z, roll, pitch, 0` from `extra["body_pose"]` = `(z, roll, pitch)` | 6 |

`head_pose` and `body_pose` are optional entries in `Reference.extra` and are
zero when absent. The target is `default_pos + action` (scale 1, no clip, no
smoothing). The 14 joints are the robot's `JOINT_NAMES` without `mouth`, in the
same order; `WbcRobot` holds the mouth at its home. No gains are sent: the servo
firmware's `position_p_gain` 200 on hardware, and the MJCF's kp 0.55 in MuJoCo.

On hiRobot's `pollen_microduck_mujoco`, each command run for 10 s from
standstill (speed over the last 5 s), `velstand` never fell:

| Command | Measured |
|---|---|
| 0 | stands, trunk at 0.116 m (without a policy it falls in about 2 s) |
| vx 0.3 / 0.4 m/s | 0.14 / 0.19 m/s |
| wz +1.0 / -1.0 rad/s | +0.39 / -0.43 rad/s |
| vx 0.2, vx -0.3, vy 0.2 from standstill | does not move |
| vx 0.4 for 4 s, then 0.2 / -0.3 / 0 | 0.10 / -0.15 / 0 m/s |

Tracking is about half the command, as in Pollen's own evaluation. From
standstill it needs vx of at least 0.3 m/s forward or 0.35 m/s backward to start, and
a turn in place needs |wz| of at least 1.0 rad/s (1.2 to the left); below that it
stands. Once walking it follows lower speeds and backward commands. It did not move
sideways in any run.

`profile_info()["locomotion"]` gives these start thresholds for each measured walking
variant (stand 1 s, then one axis held 6 s; "moves" is at least 0.3 of the command
over the last 2 s, the larger of the two directions):

| Profile (variant) | vx | vy | wz | turns in place |
|---|---|---|---|---|
| `engineai_loco/engineai_pm01` | 0.3 | – | – | no |
| `engineai_loco/engineai_t800` (`default`) | 0.25 | – | – | no |
| `roboparty_loco/rpo` (`default`) | 0.25 | 0.2 | 0.3 | yes |
| `roboparty_loco/rp1` (`default`) | 0.3 | 0.25 | 0.4 | yes |
| `agile_loco/unitree_h2` | 0.35 | 0.25 | 0.2 | yes |
| `microduck_loco/pollen_microduck` (`default`) | 0.35 | – | 1.2 | yes |
| `sonic/unitree_g1` (`default`, planner) | 0.2 | 0.2 | 0.2 | yes |
| `unitree_loco/unitree_g1` (`default`) | 0.15 | 0.5 | 0.2 | yes |
| `beni_loco/mondo_beni` (`default`) | 0.1 | – | 0.2 | yes |
| `unitree_loco/unitree_go2` (`default`) | 0.2 | 0.2 | 0.5 | yes |

A dash means the axis does not move from standstill or is not a command. 0.1 (vx, vy)
and 0.2 (wz) are the lowest values tried.

## `beni_loco`

[Mondo Robotics' Beni](https://github.com/Mondo-Robotics/Open-Beni), a two-wheeled,
self-balancing legged robot with a camera gimbal, about 0.11 m tall at the base.
The profile runs the policy Open-Beni ships with (`assets/models/policy.onnx`, MIT,
read at commit `4545b86`): a GRU whose hidden state hiWBC carries from tick to tick.
Copy the ONNX into `~/.cache/hiwbc/beni/` or set `HIWBC_BENI_MODELS`. hiRobot's
`mondo_beni_mujoco` needs the Beni MJCF: `hirobot assets fetch mondo_beni`.

```python
from hirobot import make_robot
from hiwbc.robot import WbcRobot

robot = WbcRobot(make_robot("mondo_beni_mujoco"), "beni_loco/mondo_beni",
                 direct_kp=[2.0], direct_kd=[0.0])     # head_roll_joint, as in training
```

| Variant | File |
|---|---|
| `default` | `policy.onnx` |
| `best` | `policy_best.onnx`, the repository's best-checkpoint export |

The reference is `VELOCITY` `[vx, vy, wz]`. Beni cannot move sideways, so `vy` is
ignored. As in Open-Beni's browser runtime, the command moves toward the reference by
at most 0.03 m/s (vx) and 0.06 rad/s (wz) per tick. The policy runs at 100 Hz, the
training rate (MuJoCo timestep 0.002 s, decimation 5).

The observation is the 40-value layout of `beni_velocity_flat_env_cfg.py`
(`POLICY_OBSERVATION_LAYOUT`), the same as `web/game/physics.mjs`:

| Index | Term | Width |
|---|---|---|
| 0 | `base_ang_vel` (body frame) | 3 |
| 3 | projected gravity | 3 |
| 6 | command `vx, 0, wz` (ramped) | 3 |
| 9 | `dof_pos - default_pos`: L1 R1 head_yaw L2 R2 | 5 |
| 14 | `dof_vel`: L1 R1 head_yaw L2 R2 LW RW | 7 |
| 21 | last action (raw) | 7 |
| 28 | body pose `pitch, roll, height` from `extra["body_pose"]`, default `0, 0, 0.11`, clipped to the trained range | 3 |
| 31 | gimbal `yaw, 1` from `extra["head_yaw"]`, default 0 | 2 |
| 33 | head gyro, `state.extra["head_angular_velocity"]` (profile option `head_gyro_key`) | 3 |
| 36 | jump command, all 0 | 4 |

The actions are `L1 R1 L2 R2 LW RW head_yaw`. Hips and knees get `default + 0.25 a`, and
head_yaw gets `0.5 a`. The wheels are velocity-driven with `20 a` rad/s and kp 0, which
`WbcRobot` sends as `Action.joint_velocity`. The robot must accept that field; hiRobot's
MuJoCo driver does. Gains are the training PD: hips and knees kp 0.5, kd 0.02; wheels
kp 0, kd 0.004; head_yaw kp 3, kd 0.05. `head_roll_joint` is not a policy joint, so
`WbcRobot` holds it as a direct joint.

On hiRobot's `mondo_beni_mujoco`, the segments ran back to back for 5 s each. Speeds
are averaged over the last 3 s of each segment:

| Segment | `default` | `best` |
|---|---|---|
| stand | tilt ≤ 2.5°, drifts 0.09 m/s | tilt ≤ 2.1°, 0.03 m/s |
| vx 0.3 | 0.35 m/s, tilt ≤ 2.5° | 0.33 m/s, tilt ≤ 1.9° |
| vx 0.5 | 0.50 m/s, tilt ≤ 2.0° | 0.54 m/s, tilt ≤ 1.6° |
| wz +1.0 | +1.01 rad/s, tilt ≤ 2.7° | +0.92 rad/s, tilt ≤ 2.1° |
| wz -1.0 | -1.00 rad/s, tilt ≤ 0.8° | -0.84 rad/s, tilt ≤ 2.0° |

Neither variant fell. The base stayed at or above 0.106 m (standing height is about
0.11 m). Holding the default pose with PD alone, Beni falls within a few seconds.

`velocity_limits` is `vx [-1.5, 1.5], vy 0, wz [-3, 3]` for both variants
(each command for 5 s from standstill, speeds over the
last 3 s). Every endpoint and the four corners (vx ±1.5 with wz ±3 at once) held,
tilt at most 6.0°. Alone, vx tracked within 0.06 m/s and wz within 0.2 rad/s. The
corners came closest to the limit: `best` at vx −1.5 wz −3 ran −1.41 m/s and
−2.74 rad/s. The trained ranges, vx ±2 and wz ±5, also held alone (vx +2 → 2.02 m/s,
tilt 6.6°; wz ±5 → ±5.0 rad/s). But at vx 2 with wz ±5 Beni turned at −0.4 and
+1.1 rad/s instead of ±5, so the limits stop at the measured corners.

**Simulation only.** The real Beni takes joystick-level commands and its firmware does
the balancing, so it needs no whole-body controller. hiRobot's `mondo_beni_real` is a
base with no joints that you drive with `BASE_VELOCITY`. Wrapping it in `WbcRobot`
fails at construction because the embodiment has no joints.

## `engineai_loco`

EngineAI's PM01 (`pm01_edu`, 24 joints, 41 kg) and T800 (25 joints, 85 kg)
humanoids. The profiles run the AMP walking policies exported by
[engineai_rl_lab](https://github.com/engineai-robotics/engineai_rl_lab)
(BSD-3-Clause, commit `c53f7ec`, tasks `AMP-Flat-PM01-v1` / `AMP-Flat-T800-v1`). Copy
the exports into `~/.cache/hiwbc/engineai/` or set `HIWBC_ENGINEAI_MODELS`:

| Profile, variant | File | Source (`logs/rsl_rl/...`) |
|---|---|---|
| `engineai_pm01`, `default` | `pm01_amp_walk.onnx` | `amp_velocity_flat_pm01/2026-09-14_22-46-03/export/model_19999.onnx` |
| `engineai_t800`, `default` | `t800_amp_walk.onnx` | `amp_velocity_flat_t800/2026-09-18_12-15-11/export/model_19999.onnx` (±2 cm terrain, mirror loss) |
| `engineai_t800`, `plane` | `t800_amp_walk_plane.onnx` | `amp_velocity_flat_t800/2026-09-14_20-18-10/export/model_19999.onnx` (flat, not run through hiRobot) |

hiRobot's `engineai_pm01_mujoco` and `engineai_t800_mujoco` use the MJCF of
EngineAI's native SDK (`6065bb2`), one torque motor per joint:
`hirobot assets fetch engineai_pm01 engineai_t800`. hiWBC ships
`engineai_pm01_loco` and `engineai_t800_loco`, the same robots with a `wbc` layer.

```python
from hirobot import make_robot
from hiwbc.robot import WbcRobot

pm01 = WbcRobot(make_robot("engineai_pm01_mujoco"), "engineai_loco/engineai_pm01",
                direct_kp=[50.0], direct_kd=[0.3])               # J23_HEAD_YAW
t800 = WbcRobot(make_robot("engineai_t800_mujoco"), "engineai_loco/engineai_t800",
                direct_kp=[100.0, 100.0], direct_kd=[1.0, 1.0])  # J23_HEAD_PITCH, J24_HEAD_YAW
```

The observation follows the training `PolicyCfg` (`amp_env_cfg.py`) and the SDK's
`RlLabRunner` (`rl_lab_runner.cc`). It is 1128 values: five terms of 15 frames each,
**term after term, oldest frame first**, then the command. Nothing is scaled or
clipped, because the observation normaliser is inside the ONNX. On the first tick the
current frame fills every history slot.

| Index | Term | Width |
|---|---|---|
| 0 | `dof_pos - default_pos`, 15 frames | 23 × 15 |
| 345 | `dof_vel`, 15 frames | 23 × 15 |
| 690 | last action (raw), 15 frames | 23 × 15 |
| 1035 | `base_ang_vel` (body frame), 15 frames | 3 × 15 |
| 1080 | projected gravity, 15 frames | 3 × 15 |
| 1125 | `value` (`vx, vy, wz`), unscaled | 3 |

The policy runs at 100 Hz (training: `sim.dt` 0.002 s, decimation 5).
The target is `default_pos + scale * a`, with `a` clipped to ±100 as in the runner,
which in practice is no clip. The scale is 0.5 for hip pitch, knee and ankle pitch and
0.2 for the other joints. The T800's shoulder yaw and elbow yaw use 0.05. The 23
policy joints are the SDK's `J00`..`J22`: legs, waist (PM01 `J12_WAIST_YAW`) or torso
(T800 `J12_TORSO_YAW`) yaw, then the arms. The head joints are not in the policy, so
`WbcRobot` holds them as direct joints at 0. Gains are the training PD
(`robots/pm01.py`, `robots/t800.py`). The PM01 values equal the SDK's
`rl_lab/default.yaml`.

| | hip pitch, knee | hip roll, yaw | ankles | waist / torso | arms | head |
|---|---|---|---|---|---|---|
| PM01 kp / kd | 110 / 5 | 70 / 3 | 30 / 0.3 | 50 / 3 | 50 / 0.3 | 50 / 0.3 |
| T800 kp / kd | 180 / 5 | 100 / 3 | 40 / 0.3 | 100 / 5 | shoulder pitch, elbow pitch 60; others 50 / 0.3 | 100 / 1 |

The targets go out as `ControlMode.PD`, which hiRobot's safety gate does not
range-check. That matters because the ankle targets leave the joint range. Over the
35 s run below, the PM01's ankle pitch reached +1.75 rad against a +0.72 limit, out of
range on 8–16 % of ticks per ankle joint. The T800's reached +3.15 against +0.68,
out of range on 21–54 % of ticks. A PD target is a pull toward a pose, so the
robot still walks. With `POSITION` mode, the `*_mujoco` safety gate would refuse these
commands.

On hiRobot's `engineai_pm01_mujoco` / `engineai_t800_mujoco`, the segments ran back to
back for 5 s each, with speeds averaged over the last 3 s. Neither robot fell:

| Segment | PM01 | T800 |
|---|---|---|
| stand | tilt ≤ 6.6°, base ≥ 0.814 m | tilt ≤ 3.9°, base ≥ 1.002 m |
| vx 0.5 | 0.36 m/s | 0.47 m/s |
| vx 0.8 | 0.57 m/s | 0.72 m/s |
| vx 0.5, wz +0.5 / -0.5 | 0.37 m/s, +0.34 / -0.31 rad/s | 0.48 m/s, +0.28 / -0.31 rad/s |
| wz +0.6 / -0.6 (vx 0) | +0.03 / -0.04 rad/s: does not turn | +0.02 / -0.02 rad/s: does not turn |

Training sampled vx 0.5–0.8 m/s, vy 0 and wz ±0.6 rad/s, plus 10 % standing, so the
policies walk forward only. They turn only while walking. The profiles advertise
`velocity_limits` `vx [0, 0.8], vy 0, wz [-0.5, 0.5]` (wz together with vx ≥ 0.5),
except T800 `plane`, which is unmeasured, and PM01, whose vx is `[0.4, 0.8]`. PM01
tracks about 70 % of the commanded vx at 0.5–0.8, and T800 about 90 %.

Below the trained range the two differ. From standstill (stand 1 s, then vx for 8 s,
speed over the last 4 s):

| vx command | PM01 | T800 |
|---|---|---|
| 0.10–0.20 | does not walk | does not walk |
| 0.25 | does not walk | steps off after 1.0 s, 0.16 m/s |
| 0.30 | steps off after 1.2 s, 0.13 m/s | 0.9 s, 0.26 m/s |
| 0.40 | 0.9 s, 0.24 m/s | 0.7 s, 0.37 m/s |
| 0.50 | 0.8 s, 0.35 m/s | 0.6 s, 0.48 m/s |
| 0.60 | 0.7 s, 0.43 m/s | 0.5 s, 0.56 m/s |

Neither fell (tilt ≤ 5.3°). PM01's vx lower bound is 0.4, with margin over 0.3; a
smaller non-zero vx makes it stand. 0 still means stand on both.

The SDK's `pm01_amp_walk.mnn` holds different weights from the rl_lab export. hiWBC
uses the export. EngineAI also ships a PM01 whole-body tracking (dance) policy, which
hiWBC does not support yet.

## `roboparty_loco`

[RoboParty](https://github.com/Roboparty)'s humanoids: Roboto Origin (RPO, 23
joints) and RP1 (28 joints). The profiles run the walking ONNX policies that
RoboParty's deploy runtime ships.

**The policies are GPL-3.0. hiWBC does not bundle or re-host them.**
`python -m hiwbc.setup roboparty_loco/rpo` (or `roboparty_loco/rp1`) downloads them
from [Roboparty/roboparty_inference](https://github.com/Roboparty/roboparty_inference)
at commit `49c7872` (`robots/<robot>/models/`, sha256-checked). To place them by
hand, put them in `~/.cache/hiwbc/roboparty/<robot>/`, or set `HIWBC_ROBOPARTY_MODELS`:

```text
~/.cache/hiwbc/roboparty/rpo/policy.onnx        rpo/policy_amp.onnx
~/.cache/hiwbc/roboparty/rp1/policy.onnx        rp1/policy_rough.onnx
```

hiRobot's `roboparty_rpo_mujoco` and `roboparty_rp1_mujoco` run them in
simulation. RPO's model is in hirobot-assets: `hirobot assets fetch roboparty_rpo`.
RP1's is not, because rp1_description has no license file. Clone it where hiRobot
reads it, or clone it elsewhere and point the config at it with an override:

```bash
git clone https://github.com/Roboparty/rp1_description \
    ~/.cache/hirobot/assets/roboparty/rp1_description
git -C ~/.cache/hirobot/assets/roboparty/rp1_description checkout 93cf6cd
# elsewhere: make_robot("roboparty_rp1_loco",
#     overrides={"body": {"model": {"mjcf": "<clone>/mjcf/rp1_flat.xml"}}})
```

See hiRobot's setup guides for [RPO](https://github.com/humanoidintelligence/hiRobot/blob/main/docs/setup/roboparty_rpo.md) and
[RP1](https://github.com/humanoidintelligence/hiRobot/blob/main/docs/setup/roboparty_rp1.md). hiWBC ships `roboparty_rpo_loco` and
`roboparty_rp1_loco`, the same robots with a `wbc` layer
([running a controller as a hiRobot robot](robot.md)).

```python
import hiwbc
from hirobot import make_robot
from hiwbc.robot import WbcRobot

ctrl = hiwbc.load("roboparty_loco/rpo")                     # rpo/policy.onnx
inner = make_robot("roboparty_rpo_mujoco")
robot = WbcRobot(inner, "roboparty_loco/rpo", start_seconds=0.0)
```

`start_seconds=0.0` is required in simulation. Holding the default pose with PD
alone, both robots tip forward and fall in about 1.5 s. With WbcRobot's default
3 s start ramp, which is PD only, both were on the floor before the policy took
over. hiRobot's configs start the robot in the default pose, so no ramp is needed.

| Profile | Variant | File | Stacking |
|---|---|---|---|
| `roboparty_loco/rpo` | `default` | `rpo/policy.onnx` | 10 frames, frame-major (780 inputs) |
| | `amp` | `rpo/policy_amp.onnx`, AMP-trained human-like gait | 3 frames, term-major (234) |
| `roboparty_loco/rp1` | `default` | `rp1/policy.onnx` | 3 frames, term-major (279) |
| | `rough` | `rp1/policy_rough.onnx`, trained on rough terrain | 3 frames, term-major (279) |

One frame is the training environment's policy observation (robolab, BSD-3),
unscaled:

| Term | Width |
|---|---|
| `base_ang_vel` | 3 |
| projected gravity | 3 |
| command `vx, vy, wz` | 3 |
| `dof_pos - default_pos` | n |
| `dof_vel` | n |
| last action (raw) | n |

Frames are oldest first. Frame-major puts whole frames one after another;
term-major puts each term's frames together. The first tick after a reset fills
every frame. The target is `default_pos + 0.25 * action`, with no clip. The
command is clipped to the deploy config's `clip_cmd` before it enters the
observation: vx [−0.4, 0.6], vy [−0.4, 0.4], wz [−0.8, 0.8]. For `amp` the ranges
are vx [−0.5, 2.0], vy [−0.6, 0.6], wz [−1.57, 1.57]. Gains and default pose are
the deploy config's and are sent with every target.

Joint names are the MJCF's without `_joint`. RP1's policy order is the MJCF order.
RPO's policy uses the Isaac Lab order, with left and right interleaved
(`left_thigh_yaw, right_thigh_yaw, torso, ...`). WbcRobot maps it to the
embodiment by name.

On hiRobot's MuJoCo configs, each command ran 5 s from standstill (speed
measured over the last 2.5 s), and nothing fell:

| Command | RPO `default` | RPO `amp` | RP1 `default` | RP1 `rough` |
|---|---|---|---|---|
| stand, max tilt | 1.5° | 1.4° | 0.7° | 0.4° |
| vx 0.3 | 0.34 m/s | 0.17 m/s | 0.29 m/s | 0.26 m/s |
| vx 0.5 | 0.51 m/s, 6.4° | 0.34 m/s, 9.7° | 0.47 m/s, 5.0° | 0.45 m/s, 6.5° |
| wz ±0.5 | +0.46 / −0.45 rad/s | does not turn | +0.50 / −0.49 rad/s | +0.44 / −0.45 rad/s |
| vy ±0.3 | +0.26 / −0.27 m/s | does not move | +0.24 / −0.25 m/s | +0.21 / −0.21 m/s |
| vx −0.3 | −0.36 m/s | does not move | −0.28 m/s | −0.26 m/s |

The profiles' `velocity_limits` are the ranges in which every endpoint held
for 5 s:

| | vx | vy | wz |
|---|---|---|---|
| RPO `default` | −0.3 to 0.6 | ±0.3 | ±0.8 |
| RPO `amp` | 0 to 0.5 | 0 | ±1.0 |
| RP1 (both) | −0.3 to 0.5 | ±0.3 | ±0.8 |

RP1 `default` is slow to step off forward at low speed. From standstill (stand 1 s
first) it is 0.1 m from the start after:

| vx | 0.10–0.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 | −0.30 |
|---|---|---|---|---|---|---|---|
| RP1 `default` | never (leans 2–4 cm) | 2.5 s | 1.1 s | 0.8 s | 0.5 s | 0.5 s | 0.7 s |

At vx 0.3 the policy sees 0.3 from the first tick, but its legs barely move and
both feet stay down for about 2 s; then it steps and walks at 0.29 m/s.
Standing longer first (0–5 s) or a second start
does not shorten the wait. The deploy runtime (`roboparty_inference`
`src/ros_interface.cpp`) only clips the command, as hiWBC does, and training samples vx
in −0.6 to 1.0, so this is the policy's own threshold, not the integration. The other
walking configs step off at vx 0.3 in 0.6–1.2 s: RPO 0.6 s, Beni 0.7 s, G1
`unitree_loco` 0.6 s, T800 0.9 s, PM01 1.2 s.

RPO `amp` walks forward only. It does not step sideways or backward, and it
turns in place only from about |wz| 1.0 (1.12 rad/s at 1.0). Turning while
walking works (vx 0.5, wz −0.5 gave 0.35 m/s and −0.35 rad/s). At vx 1.0 it
reached 0.90 m/s but tilted 19°, so its limit stops at 0.5.

Not supported: RP1's 24-joint version (`robots/rp1_24dof`). Its runtime low-pass
filters the PD target at 500 Hz, which a 50 Hz controller cannot reproduce.

## `agile_loco`

NVIDIA's [WBC-AGILE](https://github.com/nvidia-isaac/WBC-AGILE) velocity policy for
the Unitree H2 (31 joints), released as a LEAPP bundle:
[`nvidia/agile_wbc_unitree_h2`](https://huggingface.co/nvidia/agile_wbc_unitree_h2)
(NVIDIA Open Model License). It was exported from WBC-AGILE's `Velocity-H2-History-v0`
task, which was trained on the H2Plus USD. Simulation only.

`python -m hiwbc.setup agile_loco/unitree_h2` downloads the three files at revision
`222da1d` (sha256-checked) into `~/.cache/hiwbc/agile/` (or `HIWBC_AGILE_MODELS`):

```text
agile_velocity.yaml   agile_velocity.onnx   agile_velocity_initial_values.safetensors
```

The YAML describes the whole policy, and hiWBC reads it instead of restating it.
It gives the ONNX inputs, each with the state it is connected to, the joint order,
the 50 Hz rate, the five-step histories that the ONNX returns and gets back on the
next tick (`*_out` to `*_in`, starting from the safetensors values), the default
pose and the gains. `read_bundle` checks each of these at load and refuses a bundle
that differs, for example another rate, other joints or a feedback input with no
initial value. The runner keeps the histories between ticks, so `reset()` restores
them and `make_remote` refuses the profile.

| | |
|---|---|
| Observation | base angular velocity, base quaternion (`x, y, z, w`), command `vx, vy, wz`, all 31 joint positions and velocities; the ONNX scales and stacks them itself |
| Action | position targets and kp / kd for the 12 leg joints, waist roll and waist pitch (14) |
| Not driven | waist yaw, the 14 arm joints and the 2 head joints, held as direct joints at the training gains (`direct_kp` / `direct_kd`) |
| Commands | vx, vy ±0.5 m/s, wz ±1.0 rad/s (the trained ranges) |

hiWBC ships `unitree_h2_agile_loco`. It runs the policy in hiRobot's MuJoCo on
unitree_mujoco's `h2/scene.xml`, whose floor has contacts (hiRobot's default floor
is drawn only). It needs hiRobot 0.0.17 or later (`robots/unitree_h2_mujoco`) and
the model from `hirobot assets fetch unitree_h2`:

```python
from hirobot import Action, ControlMode, make_robot
from hiwbc import robot_configs

robot = make_robot(str(robot_configs()["unitree_h2_agile_loco"]))
robot.connect()
robot.send_action(Action(mode=ControlMode.BASE_VELOCITY, base_velocity=[0.5, 0.0, 0.0]))
```

Measured in that config, each command held for 4 s after 2 s of standing. Pelvis
height stayed between 0.92 and 0.96 m throughout:

| command | 0 | vx 0.5 | vx −0.3 | vy ±0.3 | wz ±0.8 |
|---|---|---|---|---|---|
| moved | 0.10 m drift | 1.01 m | 0.57–0.66 m | 0.87–0.94 m (±7° yaw) | 160–163° |

At low forward speed the policy stops. From standstill, at vx 0.2 it never steps,
and at vx 0.3 it walks about 0.4 m in 4 s, then stands with the command still at
0.3. At vx 0.4 and 0.5 it keeps walking, at 0.19 and 0.25 m/s over 12 s. The
controller receives the same command every tick, and the targets stop changing
when the robot stops. The stall persists with MuJoCo stepped at the training rate
(200 Hz), with joint friction removed, with armature at the training value
(0.02), and with the training actuator's 0–20 ms delay and DC-motor torque
saturation added. NVIDIA's own MuJoCo evaluation script shows the same stall on
this model. Near 0.3 the distance varies from run to run (0.2–1.4 m in 12 s), so
command 0.4 m/s or more. Training sets commands with |v| < 0.1 to zero, which does
not explain the stall at 0.2.

## `unitree_loco`: Unitree Go2

The profile `unitree_loco/unitree_go2` runs [robogauge](https://github.com/robogauge/code)'s
MoE-CTS walking policies for the Unitree Go2 quadruped (`unitree_cpp_deploy/logs/rsl_rl/`,
MIT, read at commit `f116b00`). The policy's authors ran it on a real Go2 EDU; hiWBC has
tested it only in hiRobot's MuJoCo. `python -m hiwbc.setup unitree_go2_loco` fetches both
`policy.onnx` files into `~/.cache/hiwbc/go2/<run>/` (or `$HIWBC_GO2_MODELS`). It needs
hiRobot 0.0.18 or later (`unitree_go2_mujoco`) and the Go2 MJCF; fetch it with
`hirobot assets fetch unitree_go2`.

```python
from hirobot import make_robot
import hiwbc

robot = make_robot(hiwbc.robot_configs()["unitree_go2_loco"])   # MuJoCo, needs hiRobot's unitree_go2_mujoco
```

| Variant | Run | Trained command range (vx / vy / wz) |
|---|---|---|
| `default` | `go2_moe_cts_expert_goal_137000_0.6745` (deploy config: "best model") | ±2 / ±1 / ±2 |
| `fast` | `go2_moe_cts_fast_flat_v4_fz_54k` (deploy config: "fast model") | -2..4.5 / ±0.5 / ±2 |

The controller is `unitree_loco` with `with_gait=False`, `history_length=5` and
`history_fill="first"`. Everything comes from the run's `params/deploy.yaml`:

* 50 Hz, kp 20 and kd 0.5 on all 12 joints, target = `default + 0.25 a`.
* Default pose (FL, FR, RL, RR × hip, thigh, calf): `0.1, 0.8, -1.5, -0.1, 0.8, -1.5,
  0.1, 1.0, -1.5, -0.1, 1.0, -1.5`. This is hiRobot's home pose too, so the policy takes
  over at once (`start_seconds: 0`).
* Observation (225 values): base angular velocity × 0.25, projected gravity, the command
  in m/s and rad/s × (2, 2, 0.25), joint position − default, joint velocity × 0.05, and the
  last action. Each term keeps 5 frames, term-major, oldest first.
* After `reset()` every history frame is the first observation, not zeros. This is what
  the deploy code's `ObservationTermCfg::reset` does.
* The policy's joint order is FL, FR, RL, RR. hiRobot's (the SDK's) is FR, FL, RR, RL, and
  `WbcRobot` maps the two by joint name. This matches the deploy config's `joint_ids_map`.
* Each model has three outputs; the action is `actions` (the other two are the MoE gate
  weights and a latent).

On hiRobot's `unitree_go2_mujoco`, each case started fresh: 1 s standing, then the command
for 5 s. Speeds are the body-frame mean over the last 2 s. Neither variant fell in any
case, and the base stayed between 0.33 and 0.38 m. A dash: not run.

| Command | `default` | `fast` |
|---|---|---|
| stand 5 s | drifts 0.006 m | drifts 0.05 m |
| vx +0.5 / -0.5 | +0.39 / -0.40 | – |
| vx +1.0 / -1.0 | +0.86 / -0.89 | +0.90 / -0.95 |
| vy +0.3 / -0.3 | +0.21 / -0.22 | +0.30 / – |
| vy +0.5 / -0.5 | +0.40 / -0.38 | – |
| wz +1.0 / -1.0 | +0.75 / -0.67 | +0.71 / – |
| wz +1.5 / -1.5 | +1.20 / -1.16 | – |
| vx 1.0 with wz 1.0 | 0.79 m/s, 0.80 rad/s | – |

`velocity_limits` is each run's trained range cut to hiRobot's `unitree_go2_mujoco` cap
(`safety.max_base_velocity` `[3.0, 1.0, 2.0]`). Every endpoint walked 5 s without falling:

| Variant | `velocity_limits` (vx / vy / wz) | Measured at the endpoints |
|---|---|---|
| `default` | ±2.0 / ±1.0 / ±2.0 | vx +1.81 / -1.73, vy +0.77 / -0.78, wz +1.67 / -1.62 |
| `fast` | -2.0..3.0 / ±0.5 / ±2.0 | vx +2.71 / -1.83, vy +0.50 / -0.44, wz +1.66 / -1.49 |

`default` at vx 1.5 walks at 1.35 m/s and `fast` at vx 2.0 at 1.85 m/s. The real
`unitree_go2` keeps the cap at `[1.0, 0.5, 1.5]` until it is tested on hardware, and
hiRobot clamps the command to that.

`BASE_POSE` works: a goto 1.5 m straight ahead arrived in 6.2 s, 0.10 m from the goal.
After `hold()` from vx 0.5, the base stopped within 1 s and then did not move.

**Real Go2: not tested on hardware.** hiWBC ships no real-robot config for the Go2.
hiRobot's `unitree_go2` driver defaults to sport mode (`builtin_skills: go2`). In that
mode `BASE_VELOCITY` goes to `SportClient.Move` and joint commands are refused, so the
wbc layer cannot drive the joints. To put the layer on the real robot, start from
`robots/unitree_go2` and override the body:

```yaml
defaults: [robots/unitree_go2]

assembly:
  parts:
    body:
      overrides:
        driver:
          type: unitree_sdk2
          network_interface: eth0      # your interface
          builtin_skills: null         # low-level control, no sport mode

layers:
  - type: wbc
    profile: unitree_loco/unitree_go2
```

Turn sport mode off first: lie the robot down with `stand_down` and `damp`, then switch
it off in the Unitree app. With `builtin_skills: null`, `connect()` checks the motion
switcher and raises, having sent nothing, while sport mode runs. hiRobot's
`docs/setup/unitree.md` ("Go2") has the details.

## Gains

From RoboJuDo's G1 configs (the order is each controller's joint order):

| Controller | kp | kd |
|---|---|---|
| `unitree_loco` (gait) | legs `[100, 100, 100, 150, 40, 40] * 2` | `[2, 2, 2, 4, 2, 2] * 2` |
| `amo_loco` | legs `[150, 150, 150, 300, 80, 20] * 2`, waist `[400] * 3`, arms `[80, 80, 40, 60] * 2` | legs `[2, 2, 2, 4, 2, 1] * 2`, waist `[15] * 3`, arms `[2, 2, 1, 1] * 2` |
| `smooth_loco` | legs `[200, 150, 150, 200, 20, 20] * 2`, waist `200`, arms `[40] * 8` | legs `[5, 5, 5, 5, 4, 4] * 2`, waist `5`, arms `[10] * 8` |

`unitree_loco` with `with_gait=False`, in IsaacLab order:

```python
KP = [100, 100, 200, 100, 100, 40, 100, 100, 40, 150, 150] + [40] * 18
KD = [2, 2, 5, 2, 2, 5, 2, 2, 5, 4, 4, 10, 10, 2, 2, 10, 10, 2, 2] + [10] * 10
```

## Pitfalls

- **Command in m/s passed to `unitree_loco`.** The controller multiplies by
  `max_cmd`; `value=[0.8, 0, 0]` asks for 0.64 m/s, not 0.8.
- **`smooth_loco` neutral command.** Zero is not "stand"; use `[-0.5, 0, -0.5]`
  as RoboJuDo does.
- **AMO joint subset.** `default_pos` must equal `obs_default_pos[:15]`;
  the constructor raises otherwise. Pass all 23 joints in `state`.
- **LSTM state across episodes.** `ctrl.reset()` resets the hidden state only for
  a runner with a `reset()` (`load_torchscript_runner` has one); a hand-written
  `forward_fn` around a recurrent model must provide its own.
