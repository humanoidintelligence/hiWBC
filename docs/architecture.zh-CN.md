# 架构

[English](./architecture.md) | **简体中文**

![hiWBC 架构：hiAgent（通过网络与 hiVLA 通信）调用 hiRobot 的 Robot；make_robot 把 hiWBC 的 WbcRobot 作为 wbc layer 放进栈中。WbcRobot 把命令（基座速度、动作片段、motion latent、笛卡尔目标、基座位姿、skill）转成参考，每个 tick 运行控制器（硬件上是一个线程，仿真中逐步推进），处理启动插值、命令超时和故障，并把手指等直通关节原样传递。Controller.step 依次运行 observe、forward（注入的 ONNX、TorchScript 或远程模型）和后处理，返回一个 JointTarget；hiwbc.load 根据 controller/robot profile 构建它，下面是 controllers/ 和 references/（ClipPlayer、行为）。可选的 python -m hiwbc.serve 在工作站上运行模型前向。WbcRobot 把所有关节的 PD 目标发给 hiRobot 的本体驱动，驱动与真机或 MuJoCo 通信；hiWBC 使用 hiRobot 的 register_layer、Action、Observation、DofMap、MotionClip 和运动学。](../assets/architecture.png)

快速开始的两部分就是 hiWBC 的两部分。控制器只负责计算，不占有硬件。运行它的一方读取机器人、调用
`Controller.step`，再发出返回的关节目标。通常这一方是 `WbcRobot`，即 hiWBC 注册的 hiRobot layer，所以整个栈
保留了 hiRobot 的安全门，机器人输入输出也只有一个权威来源。

`WbcRobot` 位于 hiRobot 栈中机器人的 assembly（本体、手、摄像头和音频，所以它能看到每个关节）及其安全门之上。
它本身也是一个 `Robot`，所以它上面的调用方无需改动：调用方会在 `action_modes` 中看到新的条目
（`BASE_VELOCITY`、`MOTION_CLIP`……），发送这些动作，而不是关节目标。
[hiAgent](https://github.com/humanoidintelligence/hiAgent) 中的 agent 通过 hiRobot 的 MCP 服务访问机器人，从不直接访问 hiWBC。每个 tick，layer 读取机器人、构建参考、
调用 `Controller.step`，并通过它下面的安全门发送 PD 目标。

## 核心概念

| 概念 | 职责 |
| --- | --- |
| `ControllerState` | 每个 tick 读取的本体感知：关节位置 / 速度、基座姿态（`[x, y, z, w]` 四元数）、基座角速度、可选的基座线速度。关节向量按控制器自己的关节顺序排列。 |
| `Reference` / `ReferenceKind` | 这个 tick 的命令。`VELOCITY` 在 `value` 中携带 `[vx, vy, wyaw]`，`MOTION_FRAMES` 在 `frames` 中携带命名的参考动作项，`LATENT` 在 `value` 中携带一个不透明的 motion latent。 |
| `JointTarget` | 控制器的输出：全身 PD 位置目标，可选地带有逐关节的 `kp` / `kd` 覆盖值。 |
| `Controller` | 基类。`step` 依次运行 `observe`（构建 policy 输入）→ `forward`（运行模型）→ 共享的后处理（EMA `action_beta` → 截断 → 缩放 → `+ default_pos`）。`accepts` 声明它处理哪些 `ReferenceKind`。 |
| `register_controller` / `make_controller` | 按名称的注册表；配置按名称选择控制器，无需 import 它的模块。 |
| Profile（`hiwbc.load`） | `<controller>/<robot>`：一个带有其 checkpoint 训练时所用关节顺序、增益和缩放的控制器，checkpoint 已加载。变体（variant）在一个 policy 已发布的多个 checkpoint 之间选择。 |
| `load_onnx_runner` / `load_torchscript_runner` | 把 checkpoint 文件变成控制器接收的 `forward_fn`。这是唯一 import torch 或 onnxruntime 的地方。 |
| `ClipPlayer` / 行为 | 把动作片段转成每个 tick 的参考；或者是训练进 checkpoint 的动作，用 `start_behavior` 启动。 |
| `WbcRobot`（`wbc` layer） | 一个在下层机器人上运行控制器的 hiRobot `Robot`：输入 hiRobot `Action`，每个 tick 输出 PD 目标，带有启动插值、命令超时、故障和状态。 |
| 远程前向（`runtime="remote"`，`python -m hiwbc.serve`） | 控制器在机器人上构建，它的模型调用发往工作站上的前向服务；错过截止时间的调用重复上一个目标，多次错过则进入阻尼。 |

## 仓库结构

<details open>
<summary><b>显示目录树</b></summary>

```
hiWBC/
├── src/hiwbc/
│   ├── types.py             # ControllerState / Reference（+ ReferenceKind）/ JointTarget / BehaviorSpec
│   ├── controller.py        # Controller 接口约定：observe → forward → 后处理
│   ├── registry.py          # 按名称的控制器；profile：hiwbc.load("<controller>/<robot>")
│   ├── runtime.py           # load_onnx_runner / load_torchscript_runner（checkpoint -> forward_fn）
│   ├── robot.py             # WbcRobot：hiRobot 的 "wbc" layer
│   ├── plugin.py            # hirobot.drivers entry point：register_layer("wbc")
│   ├── remote.py            # 远程模型前向：RemoteFn、make_remote、传输格式
│   ├── serve.py             # python -m hiwbc.serve：前向服务
│   ├── math_utils.py        # 四元数 / 投影重力工具函数（纯 numpy）
│   ├── configs/             # 每个 <controller>/<robot> 一份 profile：训练时的数值 + checkpoint 加载
│   │   └── sonic/unitree_g1.py  # 例如 SONIC_G1（关节顺序 / 增益 / 动作缩放）+ 观测布局
│   ├── references/          # ClipPlayer：MotionClip -> 每个 tick 的参考（重采样、朝向、窗口）
│   └── controllers/         # 平铺：每个文件一个控制器
│       ├── echo.py          # 无依赖的桩：保持默认姿态
│       ├── engineai.py      # engineai_loco：众擎 PM01 / T800（1128 维 AMP 行走，15 帧历史）
│       ├── unitree.py       # unitree_loco：速度命令行走
│       ├── smooth.py        # smooth_loco：带历史的速度命令行走
│       ├── amo.py           # amo_loco：速度 + 高度 / 躯干命令（AMO）
│       ├── microduck.py     # microduck_loco：Pollen 的 Microduck（obs.rs 的 61 维布局）
│       ├── beni.py          # beni_loco：Mondo 的 Beni（Open-Beni 的 40 维布局，GRU）
│       ├── roboparty.py     # roboparty_loco：RoboParty 的 RPO / RP1（robolab 观测，多帧堆叠）
│       ├── asap.py          # asap_tracker：相位驱动的动作跟踪
│       ├── _tracker.py      # 下面四个跟踪器的共享基类
│       ├── twist.py         # twist_tracker
│       ├── beyondmimic.py   # beyondmimic_tracker
│       ├── protomotions.py  # protomotions_tracker
│       ├── kungfubot.py     # kungfubot_tracker
│       ├── supermimic.py    # supermimic：SuperMimic 跟踪器（非官方复现）
│       ├── blinkmimic.py    # blinkmimic：BlinkMimic / XMimic 跟踪器
│       ├── sonic.py         # sonic：SONIC 编码器 → motion token → 解码器（与机器人无关）
│       └── sonic_planner.py # SONIC 的行走 planner：速度命令 -> 参考动作
├── tests/                   # pytest 测试集；policy 都是桩，不需要 GPU 或权重
├── docs/
│   ├── supported_controllers.md  # 每个控制器：policy、观测、参考
│   ├── architecture.md      # 整体结构、核心概念和这棵目录树
│   ├── guides/              # 分步指南，附完整示例，按控制器类别划分
│   └── api.md               # 公开 API 参考（中文：api.zh-CN.md）
├── assets/                  # README 和文档的图片；controllers/：GIF，hiapp/：截图
└── CHANGELOG.md             # 每个版本的变化（中文：CHANGELOG.zh-CN.md）
```

</details>
