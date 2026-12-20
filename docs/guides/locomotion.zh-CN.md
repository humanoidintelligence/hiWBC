# 速度命令行走

[English](./locomotion.md) | 简体中文

这些控制器根据摇杆式的命令让机器人行走：`ReferenceKind.VELOCITY`，`value = [vx, vy, wyaw]`（AMO 还有高度和
躯干姿态）。控制循环、关节映射和首次上电见[快速开始](getting_started.zh-CN.md)，请先阅读。

| 控制器 | Policy | G1 checkpoint（RoboJuDo `assets/models/g1/`） | 驱动的关节 |
|---|---|---|---|
| `unitree_loco` | [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) | `unitree/policy_lstm_1.pt` | 12 个腿部关节 |
| `unitree_loco`（`with_gait=False`） | [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) | `unitree/policy_wo_gait.pt` | 29 个（IsaacLab 顺序） |
| `smooth_loco` | [Smooth Humanoid Locomotion](https://github.com/zixuan417/smooth-humanoid-locomotion) | `smooth/for_test-2000-jit.pt` | 21 个 |
| `amo_loco` | [AMO](https://github.com/OpenTeleVision/AMO) | `amo/amo_jit.pt` + `adapter_jit.pt` + `adapter_norm_stats.pt` | 驱动 15 个，观测 23 个 |
| `microduck_loco` | [Microduck](https://github.com/pollen-robotics/microduck)（Pollen Robotics，不是 G1） | [microduck-policies](https://huggingface.co/pollen-robotics/microduck-policies) 的 `velstand.onnx` | 小鸭 15 个中的 14 个 |
| `beni_loco` | [Open-Beni](https://github.com/Mondo-Robotics/Open-Beni)（Mondo Robotics 的 Beni，不是 G1；只用于仿真） | Open-Beni `assets/models/` 的 `policy.onnx` | Beni 8 个中的 7 个 |
| `roboparty_loco` | [RoboParty](https://github.com/Roboparty) 的 Roboto Origin 和 RP1（不是 G1） | [roboparty_inference](https://github.com/Roboparty/roboparty_inference) 的 `policy.onnx`（GPL-3.0；`python -m hiwbc.setup` 从上游下载） | 全部 23 个（RPO）/ 28 个（RP1） |
| `agile_loco` | [WBC-AGILE](https://github.com/nvidia-isaac/WBC-AGILE)（NVIDIA；Unitree H2，不是 G1；只用于仿真） | LEAPP bundle [`nvidia/agile_wbc_unitree_h2`](https://huggingface.co/nvidia/agile_wbc_unitree_h2) | H2 的 31 个里的 14 个 |
| `unitree_loco`（Go2） | [robogauge](https://github.com/robogauge/code) MoE-CTS（Unitree Go2，不是 G1；hiWBC 只在仿真里测过） | robogauge `unitree_cpp_deploy/logs/rsl_rl/` 里的 `policy.onnx`（`python -m hiwbc.setup` 会下载） | 全部 12 个 |

除 `beni_loco`（100 Hz）外都以 50 Hz 运行。下文的关节名省略了 `_joint` 后缀。

在 MuJoCo 里按速度指令走一个随包的机器人配置：运行
[`examples/sim_walk.py`](../../examples/sim_walk.py)（`--list` 列出各配置和它要的东西）。

## 关节顺序

**12 自由度腿部**（`unitree_loco`；除 IsaacLab 外，下面每种顺序的前 12 个也是它）：

```
left_hip_pitch, left_hip_roll, left_hip_yaw, left_knee, left_ankle_pitch, left_ankle_roll,
right_hip_pitch, right_hip_roll, right_hip_yaw, right_knee, right_ankle_pitch, right_ankle_roll
```

**21 自由度**（`smooth_loco`）：先是 12 个腿部关节，然后是
`waist_yaw, left_shoulder_pitch, left_shoulder_roll, left_shoulder_yaw, left_elbow,
right_shoulder_pitch, right_shoulder_roll, right_shoulder_yaw, right_elbow`。

**23 自由度**（`amo_loco` 的观测）：先是 12 个腿部关节，然后是 `waist_yaw, waist_roll, waist_pitch`，再是
8 个手臂关节（肩 pitch / roll / yaw、肘；先左后右）。AMO 驱动前 15 个（腿部 + 腰部）。

**29 自由度 IsaacLab 顺序**（`with_gait=False` 的 `unitree_loco`）：关节按左 / 右 / 腰交错排列：

```
left_hip_pitch, right_hip_pitch, waist_yaw, left_hip_roll, right_hip_roll, waist_roll,
left_hip_yaw, right_hip_yaw, waist_pitch, left_knee, right_knee,
left_shoulder_pitch, right_shoulder_pitch, left_ankle_pitch, right_ankle_pitch,
left_shoulder_roll, right_shoulder_roll, left_ankle_roll, right_ankle_roll,
left_shoulder_yaw, right_shoulder_yaw, left_elbow, right_elbow,
left_wrist_roll, right_wrist_roll, left_wrist_pitch, right_wrist_pitch,
left_wrist_yaw, right_wrist_yaw
```

## `unitree_loco`：unitree_rl_gym（带步态）

```python
import numpy as np
import torch
from hiwbc import ControllerState, Reference, ReferenceKind, make_controller

LEG_DEFAULT = [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0] * 2
KP = [100, 100, 100, 150, 40, 40] * 2          # 在机器人一侧设置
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
    # 默认值与 RoboJuDo 的 G1 配置一致：cycle_time=0.8，max_cmd=(0.8, 0.5, 1.57)，
    # 观测缩放 ang_vel 0.25 / dof_vel 0.05 / command (2, 2, 0.25)，
    # action_scale=0.25，action_beta=0.8
)
ctrl.reset()

ref = Reference(ReferenceKind.VELOCITY, value=np.array([0.5, 0.0, 0.0]))
target = ctrl.step(state, ref)   # state：12 个腿部关节，见快速开始
```

**命令是归一化的。** `value` 每个轴的取值范围是 `[-1, 1]`，控制器把它乘以 `max_cmd`，所以 `[0.5, 0, 0]`
请求的是向前 `0.5 * 0.8 = 0.4 m/s`。正方向是向前、向左和逆时针。要用物理单位下命令，先除以 `max_cmd`。

步态时钟（`phase = t / (50 * 0.8)`）从 `reset()` 开始运行，不论机器人是否在动。`policy_lstm_1.pt` 是循环
网络：它的隐藏状态保存在模型对象中，所以每个控制器加载一个模型。`ctrl.reset()` 把它恢复到刚加载时的状态
（`load_torchscript_runner` 会保存缓冲区的快照）。

手臂和腰部不被驱动：用你自己的 PD 增益把它们保持在固定姿态。

## `unitree_loco`：unitree_rl_lab（`with_gait=False`）

unitree_rl_lab 的 policy 按 IsaacLab 顺序驱动全部 29 个关节，没有步态时钟，并接收 5 个控制周期的历史。

```python
from hiwbc.controllers.unitree_loco import ObsScales

G1_29_DEFAULT = [  # IsaacLab 顺序
    -0.1, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.3, 0.3, 0.3, -0.2, -0.2,
    0.25, -0.25, 0.0, 0.0, 0.0, 0.0, 0.97, 0.97, 0.15, -0.15, 0.0, 0.0, 0.0, 0.0,
]

ctrl = make_controller(
    "unitree_loco",
    num_actions=29,
    default_pos=G1_29_DEFAULT,
    forward_fn=forward_fn,               # 包装 policy_wo_gait.pt
    with_gait=False,
    history_length=5,
    gravity_scale=1.0,
    obs_scales=ObsScales(ang_vel=0.2, dof_vel=0.05, command=(1.0, 1.0, 1.0)),
    action_beta=1.0,                     # 这个 policy 训练时没有 EMA
)
```

观测由 6 项组成（角速度、重力、命令、关节位置、关节速度、上一个动作），每项保留 5 个控制周期：
`5 * (9 + 3 * 29) = 480` 个值。历史按项排列（term-major），且包含当前控制周期，所以 `reset()` 之后的第一个
控制周期看到的是四个全零帧，然后是当前帧。设了 `history_fill="first"`（Go2 的 profile）时，看到的是 5 份当前帧。命令仍然是归一化的，并乘以 `max_cmd`。

## `smooth_loco`

```python
from hiwbc.controllers.smooth_loco import SmoothObsScales

SMOOTH_DEFAULT = [-0.4, 0.0, 0.0, 0.8, -0.35, 0.0] * 2 + [0.0] * 9   # 21 自由度顺序

ctrl = make_controller(
    "smooth_loco",
    num_actions=21,
    default_pos=SMOOTH_DEFAULT,
    forward_fn=forward_fn,               # 包装 for_test-2000-jit.pt
    cycle_time=0.64,
    n_priv_latent=50,                    # 4 + 1 + 2 * 21 + 3，填零
    history_length=10,
    obs_scales=SmoothObsScales(ang_vel=0.25, dof_vel=0.05),
    action_scale=0.5,
    action_clip=10.0,
    action_beta=0.8,
)
```

观测由当前的本体感知块（`10 + 3 * 21 = 73`）、50 个零组成的特权信息槽，以及之前的 10 个块（最旧的在前）
组成：`73 + 50 + 730 = 853` 个值。

命令不经缩放直接进入观测。RoboJuDo 的 G1 配置把摇杆映射到下面的范围（摇杆最小 / 中位 / 最大）；照此复现，
才能给出 policy 训练时见过的命令：

| `value` 索引 | 摇杆 | 范围 |
|---|---|---|
| 0 | 左摇杆 Y | -1.5 / **-0.5** / 0.5 |
| 1 | 左摇杆 X | 0.25 / 0.0 / -0.25 |
| 2 | 右摇杆 X | 0.5 / **-0.5** / -1.5 |

中位命令是 `[-0.5, 0.0, -0.5]`，不是零。在逐周期对比检查中，这个 checkpoint（`for_test-2000`）在按脚本
行走约 7 s 后摔倒，单独在 RoboJuDo 下也同样摔倒；把它当作测试用的 checkpoint。

## `amo_loco`

AMO 用速度命令控制下半身，用高度和躯干姿态控制上半身。一个 adapter MLP 把这个命令连同手臂关节角度转换成
观测的一部分；policy 还有第二个输入，即最近 25 帧本体感知。

```python
from hiwbc import make_controller
from hiwbc.controllers.amo_loco import load_amo_runners

AMO_OBS_DEFAULT = (
    [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0] * 2         # 腿部
    + [0.0, 0.0, 0.0]                            # 腰部 yaw / roll / pitch
    + [0.5, 0.0, 0.2, 0.3, 0.5, 0.0, -0.2, 0.3]  # 手臂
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

`load_amo_runners` 需要 `torch` extra。它返回 `forward_fn`、`adapter_fn` 和 adapter 的归一化统计量；在 CPU
上运行时，它会修补已发布 TorchScript 文件中写死的 CUDA 设备常量。

`state.dof_pos` / `dof_vel` 包含全部 23 个观测关节。`target.position` 覆盖 15 个被驱动的关节；手臂不由 AMO
驱动。把手臂保持在你选定的姿态：它们的实测角度会进入观测，所以 policy 会为它们保持平衡。

命令有 7 个元素（或 3 个，此时后 4 个取自 `default_command`）：

| 索引 | 含义 | RoboJuDo 摇杆范围（最小 / 中位 / 最大） |
|---|---|---|
| 0 | 线速度，来自左摇杆 Y | -1.0 / 0.0 / 1.0 |
| 1 | 偏航命令；偏航项为 `dyaw = -value[1]` | 0.2 / 0.0 / -0.2（右摇杆 X） |
| 2 | 线速度，来自左摇杆 X | 0.8 / 0.0 / -0.8 |
| 3 | 基座高度，m | 静止时 0.75；RoboJuDo 允许 0.3 到 0.9 |
| 4, 5, 6 | 躯干 yaw、pitch、roll，rad | 静止时为 0 |

RoboJuDo 的配置把索引 0 标为 `vel_y`、索引 2 标为 `vel_x`；在硬件上使用之前，先在仿真中确认各轴方向。

```python
# 先行走，然后蹲到 0.6 m，同时让躯干前倾
walk   = Reference(ReferenceKind.VELOCITY, value=np.array([0.0, 0.0, 0.4]))
crouch = Reference(ReferenceKind.VELOCITY,
                   value=np.array([0.0, 0.0, 0.0, 0.6, 0.0, 0.3, 0.0]))
```

当三个速度元素都小于 0.1 时，步态时钟让双脚同相（站立）；超过这个值时切换为反相。逐周期对比检查覆盖了站立、
行走、转向、侧移、蹲到 0.6 m 并让躯干 pitch，以及躯干 yaw / roll，持续 24 s 没有摔倒。

有两个行为按原样照搬自 RoboJuDo，因为 checkpoint 就是在这样的条件下运行的：观测中的关节速度没有加掩码
（RoboJuDo 计算了踝关节 / 腰部的掩码，但没有应用），以及示例观测中的高度元素是 `0.75 + value[3]`。

## `microduck_loco`

[Pollen Robotics 的 Microduck](https://github.com/pollen-robotics/microduck)：高 0.25 m、15 个关节的双足小鸭，
用 Dynamixel XL330 舵机。profile 跑的是机器人自带的 ONNX policy
（[microduck-policies](https://huggingface.co/pollen-robotics/microduck-policies)，Apache-2.0），下载到
`~/.cache/hiwbc/microduck/`，或者设置 `HIWBC_MICRODUCK_MODELS`。hiRobot 的 `pollen_microduck_mujoco` 需要
Pollen `microduck_rl` 中的 Microduck MJCF：`hirobot assets fetch pollen_microduck` 下载它。

```python
import hiwbc
from hirobot import make_robot
from hiwbc.robot import WbcRobot

ctrl = hiwbc.load("microduck_loco/pollen_microduck")        # velstand.onnx
robot = WbcRobot(make_robot("pollen_microduck_mujoco"), "microduck_loco/pollen_microduck")
# 或者用自带的配置，内容相同：
robot = make_robot("pollen_microduck_loco")
```

| 变体 | 文件 | 行为 |
|---|---|---|
| `default` | `velstand.onnx` | 行走，零命令时站立，摔倒后能爬起来 |
| `walking` | `alpha_walking.onnx` | 只行走 |
| `stand` | `alpha_stand.onnx` | 只站立 |

观测是机器人自带守护进程的 61 维布局（`duck-control/src/obs.rs`），不缩放，没有历史和步态相位：

| 下标 | 项 | 宽度 |
|---|---|---|
| 0 | `base_ang_vel` | 3 |
| 3 | 投影重力 | 3 |
| 6 | `dof_pos - default_pos` | 14 |
| 20 | `dof_vel` | 14 |
| 34 | 上一步动作（原始输出） | 14 |
| 48 | `value`（`vx, vy, wz`） | 3 |
| 51 | `extra["head_pose"]`：neck pitch、head pitch / yaw / roll 偏移，rad | 4 |
| 55 | 身体 `0, 0, z, roll, pitch, 0`，取自 `extra["body_pose"]` = `(z, roll, pitch)` | 6 |

`head_pose` 和 `body_pose` 是 `Reference.extra` 里的可选项，不给就是零。目标是 `default_pos + action`（缩放 1，
不裁剪，不平滑）。14 个关节是机器人的 `JOINT_NAMES` 去掉 `mouth`，顺序不变；mouth 由 `WbcRobot` 保持在 home。
不发增益：真机用舵机固件的 `position_p_gain` 200，MuJoCo 用 MJCF 的 kp 0.55。

在 hiRobot 的 `pollen_microduck_mujoco` 上，每个命令从静止开始跑 10 s（速度取后 5 s），`velstand` 一次也没有摔：

| 命令 | 实测 |
|---|---|
| 0 | 站稳，躯干高 0.116 m（没有 policy 约 2 s 就倒） |
| vx 0.3 / 0.4 m/s | 0.14 / 0.19 m/s |
| wz +1.0 / -1.0 rad/s | +0.39 / -0.43 rad/s |
| 从静止起步 vx 0.2、vx -0.3、vy 0.2 | 不动 |
| 先 vx 0.4 走 4 s，再 0.2 / -0.3 / 0 | 0.10 / -0.15 / 0 m/s |

跟踪速度大约是命令的一半，和 Pollen 自己的评测一致。从静止起步，前进要 vx 至少 0.3 m/s，后退要 0.35 m/s；
原地转要 |wz| 至少 1.0 rad/s（向左 1.2），低于这些就站着不动。走起来以后能跟低速和后退命令。所有测试中都没有横移。

`profile_info()["locomotion"]` 给出每个实测过的行走 variant 的起步门槛（先站 1 s，再单轴保持 6 s；"动了"指最后 2 s
的速度至少是指令的 0.3 倍，取正反两个方向里大的那个）：

| Profile（variant） | vx | vy | wz | 原地转 |
|---|---|---|---|---|
| `engineai_loco/engineai_pm01` | 0.3 | – | – | 不能 |
| `engineai_loco/engineai_t800`（`default`） | 0.25 | – | – | 不能 |
| `roboparty_loco/rpo`（`default`） | 0.25 | 0.2 | 0.3 | 能 |
| `roboparty_loco/rp1`（`default`） | 0.3 | 0.25 | 0.4 | 能 |
| `agile_loco/unitree_h2` | 0.35 | 0.25 | 0.2 | 能 |
| `microduck_loco/pollen_microduck`（`default`） | 0.35 | – | 1.2 | 能 |
| `sonic/unitree_g1`（`default`，带 planner） | 0.2 | 0.2 | 0.2 | 能 |
| `unitree_loco/unitree_g1`（`default`） | 0.15 | 0.5 | 0.2 | 能 |
| `beni_loco/mondo_beni`（`default`） | 0.1 | – | 0.2 | 能 |
| `unitree_loco/unitree_go2`（`default`） | 0.2 | 0.2 | 0.5 | 能 |

"–" 表示这个轴从静止不会动，或者不是指令。0.1（vx、vy）和 0.2（wz）是测过的最小值。

## `beni_loco`

[Mondo Robotics 的 Beni](https://github.com/Mondo-Robotics/Open-Beni)：两轮自平衡的轮腿机器人，带相机云台，
站立时机身高约 0.11 m。profile 跑的是 Open-Beni 自带的策略（`assets/models/policy.onnx`，MIT，读自提交 `4545b86`），
这是一个 GRU，隐状态由 hiWBC 每拍往下传。ONNX 放到 `~/.cache/hiwbc/beni/`，或者设 `HIWBC_BENI_MODELS`。
hiRobot 的 `mondo_beni_mujoco` 要先下载 Beni 的 MJCF：`hirobot assets fetch mondo_beni`。

```python
from hirobot import make_robot
from hiwbc.robot import WbcRobot

robot = WbcRobot(make_robot("mondo_beni_mujoco"), "beni_loco/mondo_beni",
                 direct_kp=[2.0], direct_kd=[0.0])     # head_roll_joint，和训练时一样
```

| 变体 | 文件 |
|---|---|
| `default` | `policy.onnx` |
| `best` | `policy_best.onnx`，仓库里最佳检查点的导出 |

参考是 `VELOCITY` `[vx, vy, wz]`。Beni 不能横移，所以忽略 `vy`。和 Open-Beni 的浏览器端一样，命令每拍最多向参考靠近
0.03 m/s（vx）和 0.06 rad/s（wz）。策略跑 100 Hz，即训练时的频率（MuJoCo timestep 0.002 s，decimation 5）。

观测是 `beni_velocity_flat_env_cfg.py` 的 40 维布局（`POLICY_OBSERVATION_LAYOUT`），和 `web/game/physics.mjs` 相同：

| 下标 | 内容 | 宽度 |
|---|---|---|
| 0 | `base_ang_vel`（机身系） | 3 |
| 3 | 投影重力 | 3 |
| 6 | 命令 `vx, 0, wz`（经过斜坡） | 3 |
| 9 | `dof_pos - default_pos`：L1 R1 head_yaw L2 R2 | 5 |
| 14 | `dof_vel`：L1 R1 head_yaw L2 R2 LW RW | 7 |
| 21 | 上一拍动作（原始输出） | 7 |
| 28 | 身体姿态 `pitch, roll, height`，取自 `extra["body_pose"]`，默认 `0, 0, 0.11`，裁到训练范围 | 3 |
| 31 | 云台 `yaw, 1`，取自 `extra["head_yaw"]`，默认 0 | 2 |
| 33 | 头部陀螺，`state.extra["head_angular_velocity"]`（profile 选项 `head_gyro_key` 可改） | 3 |
| 36 | 跳跃命令，全 0 | 4 |

动作顺序是 `L1 R1 L2 R2 LW RW head_yaw`。髋和膝是 `default + 0.25 a`，head_yaw 是 `0.5 a`。轮子用速度控制，
目标 `20 a` rad/s、kp 0，由 `WbcRobot` 通过 `Action.joint_velocity` 发出，机器人必须接受这个字段（hiRobot 的 MuJoCo
驱动接受）。增益是训练时的 PD：髋膝 kp 0.5、kd 0.02；轮 kp 0、kd 0.004；head_yaw kp 3、kd 0.05。`head_roll_joint`
不是策略关节，由 `WbcRobot` 当直控关节保持。

在 hiRobot 的 `mondo_beni_mujoco` 上，各段连续跑，每段 5 s，速度取每段后 3 s 的平均：

| 段 | `default` | `best` |
|---|---|---|
| 站立 | 倾 ≤ 2.5°，漂 0.09 m/s | 倾 ≤ 2.1°，0.03 m/s |
| vx 0.3 | 0.35 m/s，倾 ≤ 2.5° | 0.33 m/s，倾 ≤ 1.9° |
| vx 0.5 | 0.50 m/s，倾 ≤ 2.0° | 0.54 m/s，倾 ≤ 1.6° |
| wz +1.0 | +1.01 rad/s，倾 ≤ 2.7° | +0.92 rad/s，倾 ≤ 2.1° |
| wz -1.0 | -1.00 rad/s，倾 ≤ 0.8° | -0.84 rad/s，倾 ≤ 2.0° |

两个变体都没倒，机身最低 0.106 m（站立约 0.11 m）。只用 PD 保持默认姿态，Beni 几秒内就会倒。

两个变体的 `velocity_limits` 都是 `vx [-1.5, 1.5]、vy 0、wz [-3, 3]`（每条命令
从静止跑 5 s，速度取后 3 s）。每个端点和四个角（vx ±1.5 同时 wz ±3）都没倒，倾角最大 6.0°。单轴时 vx 误差在
0.06 m/s 以内，wz 在 0.2 rad/s 以内；离上限最远的是四个角，`best` 在 vx −1.5、wz −3 跑到 −1.41 m/s、−2.74 rad/s。
训练范围 vx ±2、wz ±5 单独跑也能站住
（vx +2 → 2.02 m/s，倾 6.6°；wz ±5 → ±5.0 rad/s），但 vx 2 同时 wz ±5 时只转了 −0.4 和 +1.1 rad/s，所以上限停在
测过的四个角。

**只用于仿真。** 真机 Beni 只接受摇杆级命令，由固件自己平衡，不需要全身控制器。hiRobot 的 `mondo_beni_real`
是一个没有关节的底盘，直接用 `BASE_VELOCITY` 驱动。把它包进 `WbcRobot` 会在构造时报错，因为它没有关节。

## `engineai_loco`

众擎（EngineAI）的 PM01（`pm01_edu`，24 关节，41 kg）和 T800（25 关节，85 kg）人形机器人。profile 运行
[engineai_rl_lab](https://github.com/engineai-robotics/engineai_rl_lab)（BSD-3-Clause，提交 `c53f7ec`，任务
`AMP-Flat-PM01-v1` / `AMP-Flat-T800-v1`）导出的 AMP 行走策略。把导出文件放进 `~/.cache/hiwbc/engineai/`，或设置
`HIWBC_ENGINEAI_MODELS`：

| profile、变体 | 文件 | 来源（`logs/rsl_rl/...`） |
|---|---|---|
| `engineai_pm01`，`default` | `pm01_amp_walk.onnx` | `amp_velocity_flat_pm01/2026-09-14_22-46-03/export/model_19999.onnx` |
| `engineai_t800`，`default` | `t800_amp_walk.onnx` | `amp_velocity_flat_t800/2026-09-18_12-15-11/export/model_19999.onnx`（±2 cm 地形，镜像损失） |
| `engineai_t800`，`plane` | `t800_amp_walk_plane.onnx` | `amp_velocity_flat_t800/2026-09-14_20-18-10/export/model_19999.onnx`（平地，未在 hiRobot 上跑过） |

hiRobot 的 `engineai_pm01_mujoco` 和 `engineai_t800_mujoco` 用的是众擎原生 SDK（`6065bb2`）的 MJCF，每个关节一个力矩电机：
`hirobot assets fetch engineai_pm01 engineai_t800`。hiWBC 带了 `engineai_pm01_loco` 和 `engineai_t800_loco`，是加了 `wbc` 层的同两台机器人。

```python
from hirobot import make_robot
from hiwbc.robot import WbcRobot

pm01 = WbcRobot(make_robot("engineai_pm01_mujoco"), "engineai_loco/engineai_pm01",
                direct_kp=[50.0], direct_kd=[0.3])               # J23_HEAD_YAW
t800 = WbcRobot(make_robot("engineai_t800_mujoco"), "engineai_loco/engineai_t800",
                direct_kp=[100.0, 100.0], direct_kd=[1.0, 1.0])  # J23_HEAD_PITCH、J24_HEAD_YAW
```

观测按训练时的 `PolicyCfg`（`amp_env_cfg.py`）和 SDK 的 `RlLabRunner`（`rl_lab_runner.cc`）排列，共 1128 维：五项各
15 帧，**按项排，每项内最早的帧在前**，最后接命令。不缩放、不裁剪，观测归一化在 ONNX 内部。第一拍用当前帧填满全部历史。

| 下标 | 项 | 宽度 |
|---|---|---|
| 0 | `dof_pos - default_pos`，15 帧 | 23 × 15 |
| 345 | `dof_vel`，15 帧 | 23 × 15 |
| 690 | 上一拍动作（原始输出），15 帧 | 23 × 15 |
| 1035 | `base_ang_vel`（机体系），15 帧 | 3 × 15 |
| 1080 | 投影重力，15 帧 | 3 × 15 |
| 1125 | `value`（`vx, vy, wz`），不缩放 | 3 |

策略 100 Hz（训练时 `sim.dt` 0.002 s，decimation 5）。目标是 `default_pos + scale * a`，`a` 按 runner 裁到 ±100，实际上
等于不裁。scale 在髋俯仰、膝、踝俯仰是 0.5，其余 0.2，T800 的肩偏航和肘偏航是 0.05。23 个策略关节是 SDK 的
`J00`..`J22`：双腿、腰（PM01 `J12_WAIST_YAW`）或躯干（T800 `J12_TORSO_YAW`）偏航、双臂。头部关节不在策略里，由
`WbcRobot` 当直控关节保持在 0。增益是训练时的 PD（`robots/pm01.py`、`robots/t800.py`），PM01 的值和 SDK 的
`rl_lab/default.yaml` 相同。

| | 髋俯仰、膝 | 髋横滚、偏航 | 踝 | 腰 / 躯干 | 手臂 | 头 |
|---|---|---|---|---|---|---|
| PM01 kp / kd | 110 / 5 | 70 / 3 | 30 / 0.3 | 50 / 3 | 50 / 0.3 | 50 / 0.3 |
| T800 kp / kd | 180 / 5 | 100 / 3 | 40 / 0.3 | 100 / 5 | 肩俯仰、肘俯仰 60，其余 50 / 0.3 | 100 / 1 |

目标以 `ControlMode.PD` 发出，hiRobot 的安全闸不对它做关节范围检查。这一点很重要，因为踝关节的目标会超出关节范围。
在下面 35 s 的连续运行里，PM01 踝俯仰目标最高 +1.75 rad（上限 +0.72），各踝关节有 8–16 % 的拍超限；T800 最高
+3.15（上限 +0.68），超限 21–54 % 的拍。PD 目标是朝某个姿态的拉力，所以机器人照样能走。若改用 `POSITION`，
`*_mujoco` 配置的安全闸会拒绝这些命令。

在 hiRobot 的 `engineai_pm01_mujoco` / `engineai_t800_mujoco` 上，各段连续跑，每段 5 s，速度取每段后 3 s 的平均。两台都没倒：

| 段 | PM01 | T800 |
|---|---|---|
| 站立 | 倾 ≤ 6.6°，基座 ≥ 0.814 m | 倾 ≤ 3.9°，基座 ≥ 1.002 m |
| vx 0.5 | 0.36 m/s | 0.47 m/s |
| vx 0.8 | 0.57 m/s | 0.72 m/s |
| vx 0.5，wz +0.5 / -0.5 | 0.37 m/s，+0.34 / -0.31 rad/s | 0.48 m/s，+0.28 / -0.31 rad/s |
| wz +0.6 / -0.6（vx 0） | +0.03 / -0.04 rad/s：转不起来 | +0.02 / -0.02 rad/s：转不起来 |

训练采样的命令是 vx 0.5–0.8 m/s、vy 0、wz ±0.6 rad/s，另有 10 % 站立，所以策略只会向前走，也只有边走边转才转得动。
profile 给出的 `velocity_limits` 是 `vx [0, 0.8]、vy 0、wz [-0.5, 0.5]`（wz 要配合 vx ≥ 0.5）；T800 `plane` 没测，不给；
PM01 的 vx 是 `[0.4, 0.8]`。vx 在 0.5–0.8 时，PM01 实际 vx 约为命令的 70 %，T800 约 90 %。

低于训练范围时两台不一样。从静止起步（先站 1 s，再给 vx 8 s，速度取后 4 s）：

| vx 命令 | PM01 | T800 |
|---|---|---|
| 0.10–0.20 | 走不起来 | 走不起来 |
| 0.25 | 走不起来 | 1.0 s 后起步，0.16 m/s |
| 0.30 | 1.2 s 后起步，0.13 m/s | 0.9 s，0.26 m/s |
| 0.40 | 0.9 s，0.24 m/s | 0.7 s，0.37 m/s |
| 0.50 | 0.8 s，0.35 m/s | 0.6 s，0.48 m/s |
| 0.60 | 0.7 s，0.43 m/s | 0.5 s，0.56 m/s |

两台都没倒（倾角 ≤ 5.3°）。PM01 的 vx 下限定为 0.4，比 0.3 留了余量；更小的非零 vx 只会让它站着。两台的 0 都表示站住。

SDK 自带的 `pm01_amp_walk.mnn` 和 rl_lab 导出的权重不同，hiWBC 用的是导出的那份。众擎还发布了 PM01 的全身跟踪（跳舞）策略，
hiWBC 暂不支持。

## `roboparty_loco`

[RoboParty](https://github.com/Roboparty) 的人形机器人：Roboto Origin（RPO，23 个关节）和 RP1（28 个关节）。
profile 运行 RoboParty 部署程序自带的行走 ONNX policy。

**这些 policy 是 GPL-3.0，hiWBC 不打包也不重新托管它们。** `python -m hiwbc.setup roboparty_loco/rpo`
（或 `roboparty_loco/rp1`）从 [Roboparty/roboparty_inference](https://github.com/Roboparty/roboparty_inference)
的提交 `49c7872` 下载（`robots/<robot>/models/`，校验 sha256）。手动放置时，放到 `~/.cache/hiwbc/roboparty/<robot>/`，
或者设置 `HIWBC_ROBOPARTY_MODELS`：

```text
~/.cache/hiwbc/roboparty/rpo/policy.onnx        rpo/policy_amp.onnx
~/.cache/hiwbc/roboparty/rp1/policy.onnx        rp1/policy_rough.onnx
```

hiRobot 的 `roboparty_rpo_mujoco` 和 `roboparty_rp1_mujoco` 在仿真中运行它们。RPO 的模型在 hirobot-assets 里：
`hirobot assets fetch roboparty_rpo`。RP1 的不在，因为 rp1_description 没有许可文件。把它 clone 到 hiRobot 读的位置，
或者 clone 到别处，再用 override 把配置指过去：

```bash
git clone https://github.com/Roboparty/rp1_description \
    ~/.cache/hirobot/assets/roboparty/rp1_description
git -C ~/.cache/hirobot/assets/roboparty/rp1_description checkout 93cf6cd
# 放在别处时：make_robot("roboparty_rp1_loco",
#     overrides={"body": {"model": {"mjcf": "<clone>/mjcf/rp1_flat.xml"}}})
```

见 hiRobot 的 [RPO](https://github.com/humanoidintelligence/hiRobot/blob/main/docs/setup/roboparty_rpo.zh-CN.md) 和 [RP1](https://github.com/humanoidintelligence/hiRobot/blob/main/docs/setup/roboparty_rp1.zh-CN.md) 设置指南。hiWBC 带了
`roboparty_rpo_loco` 和 `roboparty_rp1_loco`，是加了 `wbc` 层的同两台机器人（[把控制器作为 hiRobot 机器人运行](robot.zh-CN.md)）。

```python
import hiwbc
from hirobot import make_robot
from hiwbc.robot import WbcRobot

ctrl = hiwbc.load("roboparty_loco/rpo")                     # rpo/policy.onnx
inner = make_robot("roboparty_rpo_mujoco")
robot = WbcRobot(inner, "roboparty_loco/rpo", start_seconds=0.0)
```

仿真中必须设 `start_seconds=0.0`。只用 PD 保持默认姿态时，两台机器人约 1.5 s 就向前倒下。用 WbcRobot 默认的
3 s 启动插值（只有 PD）时，两台都在 policy 接手之前倒在了地上。hiRobot 的配置让机器人从默认姿态开始，所以不需要插值。

| Profile | 变体 | 文件 | 堆叠 |
|---|---|---|---|
| `roboparty_loco/rpo` | `default` | `rpo/policy.onnx` | 10 帧，按帧排（780 维输入） |
| | `amp` | `rpo/policy_amp.onnx`，AMP 训练的拟人步态 | 3 帧，按项排（234） |
| `roboparty_loco/rp1` | `default` | `rp1/policy.onnx` | 3 帧，按项排（279） |
| | `rough` | `rp1/policy_rough.onnx`，在崎岖地形上训练 | 3 帧，按项排（279） |

一帧是训练环境（robolab，BSD-3）的 policy 观测，不缩放：

| 项 | 宽度 |
|---|---|
| `base_ang_vel` | 3 |
| 投影重力 | 3 |
| 命令 `vx, vy, wz` | 3 |
| `dof_pos - default_pos` | n |
| `dof_vel` | n |
| 上一步动作（原始输出） | n |

帧从旧到新。按帧排是整帧依次排列；按项排是每一项的各帧排在一起。reset 后的第一个 tick 用当前帧填满所有帧。
目标是 `default_pos + 0.25 * action`，不裁剪。命令进观测前先按部署配置的 `clip_cmd` 裁剪：vx [−0.4, 0.6]、
vy [−0.4, 0.4]、wz [−0.8, 0.8]；`amp` 是 vx [−0.5, 2.0]、vy [−0.6, 0.6]、wz [−1.57, 1.57]。增益和默认姿态取自
部署配置，随每个目标一起发送。

关节名是 MJCF 的名字去掉 `_joint`。RP1 的 policy 顺序就是 MJCF 顺序。RPO 的 policy 用 Isaac Lab 顺序，左右交替
（`left_thigh_yaw, right_thigh_yaw, torso, ...`）；WbcRobot 按名字映射到本体。

在 hiRobot 的 MuJoCo 配置上，每个命令从静止开始跑 5 s（速度取后 2.5 s），没有一次摔倒：

| 命令 | RPO `default` | RPO `amp` | RP1 `default` | RP1 `rough` |
|---|---|---|---|---|
| 站立，最大倾角 | 1.5° | 1.4° | 0.7° | 0.4° |
| vx 0.3 | 0.34 m/s | 0.17 m/s | 0.29 m/s | 0.26 m/s |
| vx 0.5 | 0.51 m/s，6.4° | 0.34 m/s，9.7° | 0.47 m/s，5.0° | 0.45 m/s，6.5° |
| wz ±0.5 | +0.46 / −0.45 rad/s | 不转 | +0.50 / −0.49 rad/s | +0.44 / −0.45 rad/s |
| vy ±0.3 | +0.26 / −0.27 m/s | 不动 | +0.24 / −0.25 m/s | +0.21 / −0.21 m/s |
| vx −0.3 | −0.36 m/s | 不动 | −0.28 m/s | −0.26 m/s |

profile 的 `velocity_limits` 是每个端点都跑满 5 s 没摔的范围：

| | vx | vy | wz |
|---|---|---|---|
| RPO `default` | −0.3 到 0.6 | ±0.3 | ±0.8 |
| RPO `amp` | 0 到 0.5 | 0 | ±1.0 |
| RP1（两个变体） | −0.3 到 0.5 | ±0.3 | ±0.8 |

RP1 `default` 低速向前起步慢。从静止起步（先站 1 s），离起点 0.1 m 所需时间：

| vx | 0.10–0.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 | −0.30 |
|---|---|---|---|---|---|---|---|
| RP1 `default` | 一直不走（前倾 2–4 cm） | 2.5 s | 1.1 s | 0.8 s | 0.5 s | 0.5 s | 0.7 s |

vx 0.3 时策略从第一拍就收到 0.3，但大约 2 s 里腿几乎不动、两脚都着地，之后才迈步，以 0.29 m/s 走。
先站 0–5 s 再给命令、或者第二次起步，都不会缩短这段等待。部署程序
（`roboparty_inference` 的 `src/ros_interface.cpp`）只对命令做截断，和 hiWBC 一样；训练时 vx 在 −0.6 到 1.0 采样。
所以这是策略本身的起步门槛，不是接入的问题。其他行走配置在 vx 0.3 时 0.6–1.2 s 起步：RPO 0.6 s、Beni 0.7 s、
G1 `unitree_loco` 0.6 s、T800 0.9 s、PM01 1.2 s。

RPO `amp` 只会向前走：不横移、不后退，原地转向要 |wz| 大约 1.0 才转（1.0 时 1.12 rad/s）。边走边转可以
（vx 0.5、wz −0.5 得到 0.35 m/s、−0.35 rad/s）。vx 1.0 时达到 0.90 m/s，但倾角到了 19°，所以上限定在 0.5。

不支持：RP1 的 24 关节版本（`robots/rp1_24dof`）。它的部署程序在 500 Hz 上对 PD 目标做低通滤波，50 Hz 的控制器复现不了。

## `agile_loco`

NVIDIA [WBC-AGILE](https://github.com/nvidia-isaac/WBC-AGILE) 给 Unitree H2（31 关节）的速度策略，以 LEAPP
bundle 发布：[`nvidia/agile_wbc_unitree_h2`](https://huggingface.co/nvidia/agile_wbc_unitree_h2)（NVIDIA Open
Model License）。它由 WBC-AGILE 的 `Velocity-H2-History-v0` 导出，训练用的是 H2Plus 的 USD。只用于仿真。

`python -m hiwbc.setup agile_loco/unitree_h2` 下载 revision `222da1d` 的三个文件（校验 sha256），放到
`~/.cache/hiwbc/agile/`（或 `HIWBC_AGILE_MODELS`）：

```text
agile_velocity.yaml   agile_velocity.onnx   agile_velocity_initial_values.safetensors
```

YAML 描述了整个策略，hiWBC 直接读它，不另外抄一份：ONNX 的各个输入及各自接的状态、关节顺序、50 Hz、
ONNX 输出后在下一拍送回的 5 步历史（`*_out` 到 `*_in`，初值来自 safetensors）、默认姿态和增益。
`read_bundle` 加载时逐项检查，不一致就拒绝（例如别的频率、别的关节、某个反馈输入没有初值）。
runner 在两拍之间保存历史，所以 `reset()` 会把它们恢复成初值，`make_remote` 拒绝这个 profile。

| | |
|---|---|
| 观测 | 基座角速度、基座四元数（`x, y, z, w`）、命令 `vx, vy, wz`、全部 31 个关节的位置和速度；缩放和堆叠在 ONNX 里做 |
| 动作 | 12 个腿关节、腰 roll 和腰 pitch（14 个）的位置目标和 kp / kd |
| 不驱动 | 腰 yaw、14 个手臂关节和 2 个头部关节，作为 direct joint 按训练增益保持（`direct_kp` / `direct_kd`） |
| 命令 | vx、vy ±0.5 m/s，wz ±1.0 rad/s（训练范围） |

hiWBC 随包提供 `unitree_h2_agile_loco`。它在 hiRobot 的 MuJoCo 里跑这个策略，模型用 unitree_mujoco 的
`h2/scene.xml`，那里的地面有接触（hiRobot 默认的地面只显示）。需要 hiRobot 0.0.17 或更高版本
（`robots/unitree_h2_mujoco`），以及 `hirobot assets fetch unitree_h2` 下载的模型：

```python
from hirobot import Action, ControlMode, make_robot
from hiwbc import robot_configs

robot = make_robot(str(robot_configs()["unitree_h2_agile_loco"]))
robot.connect()
robot.send_action(Action(mode=ControlMode.BASE_VELOCITY, base_velocity=[0.5, 0.0, 0.0]))
```

在这个配置里先站 2 s，每个命令保持 4 s 测得的结果，全程骨盆高度在 0.92 到 0.96 m 之间：

| 命令 | 0 | vx 0.5 | vx −0.3 | vy ±0.3 | wz ±0.8 |
|---|---|---|---|---|---|
| 移动 | 漂移 0.10 m | 1.01 m | 0.57–0.66 m | 0.87–0.94 m（偏航 ±7°） | 160–163° |

前进速度低时策略会停下。从静止起步，vx 0.2 一步不迈；vx 0.3 在 4 s 内走约 0.4 m，然后在命令仍是 0.3
时站住。vx 0.4 和 0.5 会一直走，12 s 内平均 0.19 和 0.25 m/s。控制器每拍收到的命令不变，机器人停下后
目标也不再变化。MuJoCo 按训练频率（200 Hz）步进、去掉关节摩擦、armature 用训练值（0.02）、补上训练执行器
0–20 ms 的延迟和 DC 电机力矩饱和，都还会停。NVIDIA 自己的 MuJoCo 评测脚本在这个模型上也一样停。0.3 附近每次
跑的距离不一样（12 s 内 0.2–1.4 m），命令请给 0.4 m/s 以上。训练时会把 |v| < 0.1 的命令置零，这解释不了 0.2
时的停顿。

## `unitree_loco`：Unitree Go2

profile `unitree_loco/unitree_go2` 跑 [robogauge](https://github.com/robogauge/code) 给 Unitree Go2
四足训练的 MoE-CTS 行走策略（`unitree_cpp_deploy/logs/rsl_rl/`，MIT，读的是 `f116b00` 提交）。策略作者在真机
Go2 EDU 上跑过，hiWBC 只在 hiRobot 的 MuJoCo 里测过。`python -m hiwbc.setup unitree_go2_loco` 会把两个
`policy.onnx` 下载到 `~/.cache/hiwbc/go2/<run>/`（或 `$HIWBC_GO2_MODELS`）。需要 hiRobot 0.0.18
或更高版本（`unitree_go2_mujoco`）和 Go2 的 MJCF；用 `hirobot assets fetch unitree_go2` 下载。

```python
from hirobot import make_robot
import hiwbc

robot = make_robot(hiwbc.robot_configs()["unitree_go2_loco"])   # MuJoCo，需要 hiRobot 的 unitree_go2_mujoco
```

| 变体 | run | 训练时的命令范围（vx / vy / wz） |
|---|---|---|
| `default` | `go2_moe_cts_expert_goal_137000_0.6745`（部署配置里的 "best model"） | ±2 / ±1 / ±2 |
| `fast` | `go2_moe_cts_fast_flat_v4_fz_54k`（部署配置里的 "fast model"） | -2..4.5 / ±0.5 / ±2 |

控制器是 `unitree_loco`，`with_gait=False`、`history_length=5`、`history_fill="first"`。数值都取自 run 的
`params/deploy.yaml`：

* 50 Hz，12 个关节都是 kp 20、kd 0.5，目标 = `default + 0.25 a`。
* 默认姿态（FL、FR、RL、RR × hip、thigh、calf）：`0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5,
  -0.1, 1.0, -1.5`。这也是 hiRobot 的 home 姿态，所以策略一开始就接管（`start_seconds: 0`）。
* 观测（225 维）：机身角速度 × 0.25、投影重力、命令（m/s、rad/s）× (2, 2, 0.25)、关节位置 − 默认、关节速度 × 0.05、
  上一拍动作。每项保留 5 帧，按项排列，旧帧在前。
* `reset()` 之后历史的每一帧都是第一次的观测，不是 0。部署代码的 `ObservationTermCfg::reset` 就是这样做的。
* 策略的关节顺序是 FL、FR、RL、RR，hiRobot（也就是 SDK）的是 FR、FL、RR、RL，`WbcRobot` 按关节名对应。
  这和部署配置的 `joint_ids_map` 一致。
* 每个模型有三个输出，动作取 `actions`（另外两个是 MoE 门控权重和一个隐变量）。

在 hiRobot 的 `unitree_go2_mujoco` 上，每个用例都重新开始：先站 1 s，再给命令 5 s。速度是最后 2 s 机身系下的平均值。
两个变体在所有用例里都没有倒，机身高度保持在 0.33 到 0.38 m。短横表示没测。

| 命令 | `default` | `fast` |
|---|---|---|
| 站 5 s | 漂移 0.006 m | 漂移 0.05 m |
| vx +0.5 / -0.5 | +0.39 / -0.40 | – |
| vx +1.0 / -1.0 | +0.86 / -0.89 | +0.90 / -0.95 |
| vy +0.3 / -0.3 | +0.21 / -0.22 | +0.30 / – |
| vy +0.5 / -0.5 | +0.40 / -0.38 | – |
| wz +1.0 / -1.0 | +0.75 / -0.67 | +0.71 / – |
| wz +1.5 / -1.5 | +1.20 / -1.16 | – |
| vx 1.0 同时 wz 1.0 | 0.79 m/s，0.80 rad/s | – |

`velocity_limits` 是每个 run 的训练范围，再截到 hiRobot `unitree_go2_mujoco` 的上限
（`safety.max_base_velocity` `[3.0, 1.0, 2.0]`）以内。每个端点都走了 5 s，没有倒：

| 变体 | `velocity_limits`（vx / vy / wz） | 端点实测 |
|---|---|---|
| `default` | ±2.0 / ±1.0 / ±2.0 | vx +1.81 / -1.73，vy +0.77 / -0.78，wz +1.67 / -1.62 |
| `fast` | -2.0..3.0 / ±0.5 / ±2.0 | vx +2.71 / -1.83，vy +0.50 / -0.44，wz +1.66 / -1.49 |

`default` 在 vx 1.5 时走 1.35 m/s，`fast` 在 vx 2.0 时走 1.85 m/s。真机 `unitree_go2` 的上限在上真机测过之前
仍是 `[1.0, 0.5, 1.5]`，hiRobot 会把命令截到这个范围。

`BASE_POSE` 可用：正前方 1.5 m 的 goto 用 6.2 s 到达，离目标 0.10 m。以 vx 0.5 行走时调 `hold()`，机身 1 s 内停住，
之后不再移动。

**真机 Go2：没在硬件上测过。** hiWBC 不带 Go2 的真机配置。hiRobot 的 `unitree_go2` 驱动默认是 sport mode
（`builtin_skills: go2`），这时 `BASE_VELOCITY` 走 `SportClient.Move`，关节命令会被拒绝，wbc layer 驱动不了关节。
要在真机上加这一层，从 `robots/unitree_go2` 出发，覆盖 body：

```yaml
defaults: [robots/unitree_go2]

assembly:
  parts:
    body:
      overrides:
        driver:
          type: unitree_sdk2
          network_interface: eth0      # 换成你的网口
          builtin_skills: null         # 底层控制，不用 sport mode

layers:
  - type: wbc
    profile: unitree_loco/unitree_go2
```

先关掉 sport mode：用 `stand_down` 和 `damp` 让机器人趴下，再在 Unitree app 里关掉。设了 `builtin_skills: null`
后，`connect()` 会先问 motion switcher，sport mode 还在跑就报错，什么都不发。细节见 hiRobot 的
`docs/setup/unitree.md`（"Go2"）。

## 增益

来自 RoboJuDo 的 G1 配置（顺序为各控制器的关节顺序）：

| 控制器 | kp | kd |
|---|---|---|
| `unitree_loco`（带步态） | 腿部 `[100, 100, 100, 150, 40, 40] * 2` | `[2, 2, 2, 4, 2, 2] * 2` |
| `amo_loco` | 腿部 `[150, 150, 150, 300, 80, 20] * 2`，腰部 `[400] * 3`，手臂 `[80, 80, 40, 60] * 2` | 腿部 `[2, 2, 2, 4, 2, 1] * 2`，腰部 `[15] * 3`，手臂 `[2, 2, 1, 1] * 2` |
| `smooth_loco` | 腿部 `[200, 150, 150, 200, 20, 20] * 2`，腰部 `200`，手臂 `[40] * 8` | 腿部 `[5, 5, 5, 5, 4, 4] * 2`，腰部 `5`，手臂 `[10] * 8` |

`with_gait=False` 的 `unitree_loco`，按 IsaacLab 顺序：

```python
KP = [100, 100, 200, 100, 100, 40, 100, 100, 40, 150, 150] + [40] * 18
KD = [2, 2, 5, 2, 2, 5, 2, 2, 5, 4, 4, 10, 10, 2, 2, 10, 10, 2, 2] + [10] * 10
```

## 常见的坑

- **给 `unitree_loco` 传入以 m/s 为单位的命令。** 控制器会乘以 `max_cmd`；`value=[0.8, 0, 0]` 请求的是
  0.64 m/s，不是 0.8。
- **`smooth_loco` 的中位命令。** 零不代表"站住"；像 RoboJuDo 那样使用 `[-0.5, 0, -0.5]`。
- **AMO 的关节子集。** `default_pos` 必须等于 `obs_default_pos[:15]`，否则构造函数会报错。`state` 中要传入
  全部 23 个关节。
- **跨 episode 的 LSTM 状态。** 只有当 runner 带有 `reset()` 时（`load_torchscript_runner` 有），`ctrl.reset()`
  才会重置隐藏状态；包装循环网络模型的手写 `forward_fn` 必须自己提供重置。
