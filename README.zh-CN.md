# 👋 hiWBC：人形机器人的统一全身控制层

<div align="center">

**作者：**[人形智能小组](https://humanoidintelligence.github.io)

[OpenMOSS](https://openmoss.ai) / [上海创智学院](https://www.sii.edu.cn/) / [复旦大学](https://www.fudan.edu.cn/)

[English](./README.md) | **简体中文** · **文档：** [支持的控制器](docs/supported_controllers.zh-CN.md) · [指南](docs/guides/README.zh-CN.md) · [架构](docs/architecture.zh-CN.md) · [API 参考](docs/api.zh-CN.md) · [更新日志](CHANGELOG.zh-CN.md) · [贡献指南](CONTRIBUTING.md) · [PyPI](https://pypi.org/project/hiwbc/)

**配套项目：** [hiRobot](https://github.com/humanoidintelligence/hiRobot) · [hiVLA](https://github.com/humanoidintelligence/hiVLA) · [hiTool](https://github.com/humanoidintelligence/hiTool) · [hiAgent](https://github.com/humanoidintelligence/hiAgent) · [hiUI](https://github.com/humanoidintelligence/hiUI)

<!-- controller-gallery:start -->

<table>
<tr><td colspan="5" align="center"><img src="assets/real/photo_1.png" width="172" height="104" alt="Humanoid robots performing whole-body motions (1)"><img src="assets/real/photo_2.png" width="172" height="104" alt="Humanoid robots performing whole-body motions (2)"><img src="assets/real/photo_3.png" width="165" height="104" alt="Humanoid robots performing whole-body motions (3)"><img src="assets/real/photo_4.png" width="157" height="104" alt="Humanoid robots performing whole-body motions (4)"><img src="assets/real/photo_5.png" width="92" height="104" alt="Humanoid robots performing whole-body motions (5)"></td></tr>
<tr><td align="center"><a href="docs/guides/locomotion.zh-CN.md#unitree_locounitree_rl_gym带步态"><img src="assets/controllers/unitree_loco.gif" width="130" alt="unitree_loco"></a><br><sub>unitree_loco</sub></td><td align="center"><a href="docs/guides/motion_tracking.zh-CN.md#asap_tracker"><img src="assets/controllers/asap_tracker.gif" width="130" alt="asap_tracker"></a><br><sub>asap_tracker</sub></td><td align="center"><a href="docs/guides/motion_tracking.zh-CN.md#beyondmimic_tracker"><img src="assets/controllers/beyondmimic_tracker.gif" width="130" alt="beyondmimic_tracker"></a><br><sub>beyondmimic_tracker</sub></td><td align="center"><a href="docs/guides/motion_tracking.zh-CN.md#twist_tracker"><img src="assets/controllers/twist_tracker.gif" width="130" alt="twist_tracker"></a><br><sub>twist_tracker</sub></td><td align="center"><a href="docs/guides/motion_tracking.zh-CN.md#kungfubot_tracker"><img src="assets/controllers/kungfubot_tracker.gif" width="130" alt="kungfubot_tracker"></a><br><sub>kungfubot_tracker</sub></td></tr>
<tr><td align="center"><a href="docs/guides/sonic.zh-CN.md#4-跟踪参考动作joint-模式"><img src="assets/controllers/sonic.gif" width="130" alt="sonic"></a><br><sub>sonic</sub></td><td align="center"><a href="docs/guides/motion_tracking.zh-CN.md#supermimic"><img src="assets/controllers/supermimic.gif" width="130" alt="supermimic"></a><br><sub>supermimic</sub></td><td align="center"><a href="docs/guides/motion_tracking.zh-CN.md#blinkmimic"><img src="assets/controllers/blinkmimic.gif" width="130" alt="blinkmimic"></a><br><sub>blinkmimic</sub></td><td align="center"><a href="docs/guides/motion_tracking.zh-CN.md#xmimic"><img src="assets/controllers/xmimic.gif" width="130" alt="xmimic"></a><br><sub>xmimic</sub></td><td align="center"><a href="docs/guides/motion_tracking.zh-CN.md#anchor"><img src="assets/controllers/anchor.gif" width="130" alt="anchor"></a><br><sub>anchor</sub></td></tr>
<tr><td align="center"><a href="docs/guides/locomotion.zh-CN.md#engineai_loco"><img src="assets/controllers/engineai_loco.gif" width="130" alt="engineai_loco"></a><br><sub>engineai_loco</sub></td><td align="center"><a href="docs/guides/locomotion.zh-CN.md#unitree_locounitree-go2"><img src="assets/controllers/unitree_go2_loco.gif" width="130" alt="unitree_go2_loco"></a><br><sub>unitree_go2_loco</sub></td><td align="center"><a href="docs/guides/locomotion.zh-CN.md#microduck_loco"><img src="assets/controllers/microduck_loco.gif" width="130" alt="microduck_loco"></a><br><sub>microduck_loco</sub></td><td align="center"><a href="docs/guides/locomotion.zh-CN.md#beni_loco"><img src="assets/controllers/beni_loco.gif" width="130" alt="beni_loco"></a><br><sub>beni_loco</sub></td><td align="center"><a href="docs/supported_controllers.zh-CN.md"><img src="assets/controllers/more.png" width="130" alt="查看全部 →"></a><br><sub><a href="docs/supported_controllers.zh-CN.md">查看全部 →</a></sub></td></tr>
</table>

<!-- controller-gallery:end -->

</div>


<!-- toc -->

<details>
<summary><b>目录</b></summary>

- [简介](#简介)
- [架构](#架构)
- [统一接口](#统一接口)
- [支持的控制器](#支持的控制器)
- [仓库结构](#仓库结构)
- [快速开始](#快速开始)
- [下一步](#下一步)
- [联系方式](#联系方式)
- [引用](#引用)
- [致谢](#致谢)
- [许可证](#许可证)

</details>

<!-- /toc -->

## 简介

hiWBC 是人形机器人的**全身控制**层。它接收一条高层命令（速度、参考动作或 motion latent）和机器人的状态，
以控制频率输出保持平衡的全身关节目标，所以上层不用处理平衡，也不用碰厂商的控制循环。

- **一个接口约定，多种控制器**：行走 policy、动作跟踪器和 SONIC 行为基础模型都在
  `(state, reference) -> joint targets` 之后运行；换一个控制器不用改机器人代码。
- **与命令来源无关**：手柄的速度、动作播放器或 VR 遥操作的参考帧，或者来自 VLA
  （[hiVLA](https://github.com/humanoidintelligence/hiVLA)）的 motion latent，都走同一个接口约定。
- **作为 hiRobot 的 layer**：[hiRobot](https://github.com/humanoidintelligence/hiRobot) 配置里有 `wbc` layer 时，
  机器人接收的不再是关节目标，而是基座速度、走到某个位姿的目标、手部位姿和动作片段。命令停止时站住，出现任何故障时进入阻尼。
- **与原部署逐 tick 对齐**：每个控制器都复现其 policy 训练时的观测，并在 MuJoCo 中与 RoboJuDo、NVIDIA 的 C++
  SONIC 部署或 policy 自己的代码逐 tick 对比过。
- **文档详细**：每类控制器一份指南，覆盖 checkpoint 加载、关节顺序、训练时的取值、增益、首次上电和常见的坑。
- **解耦设计**：每个控制器一个文件夹，每个 `<controller>/<robot>` 一份 profile，模型前向是注入的，
  所以测试不需要权重，新控制器也不用改 layer 或 hiRobot。

> [!WARNING]
> **状态：早期开发中。** API 尚不稳定，随时可能变动。
>
> **真机安全。** 受软件控制的机器人可能伤人，也可能损坏自身。在硬件上运行之前，请仔细阅读本仓库，以及
> hiRobot 中你的机器人的[设置指南](https://github.com/humanoidintelligence/hiRobot/tree/main/docs/setup)。
> 这一版只在仿真中运行过；只有 [RoboJuDo](https://github.com/HansZ8/RoboJuDo) 部署的 policy 上过真机，是之前通过
> RoboJuDo 跑的（见[支持的控制器](#支持的控制器)）。
> 先在仿真中调试到能用，再一步步转到真机：先只读，再把机器人吊在龙门架上用低增益
> 运行，急停放在手边，机器人够得着的范围内不站人。`wbc` layer 的启动插值、超时站住和故障阻尼
> （[指南](docs/guides/robot.zh-CN.md)）都代替不了龙门架和急停。

## 架构

![hiWBC 架构：hiAgent（通过网络与 hiVLA 通信）调用 hiRobot 的 Robot；make_robot 把 hiWBC 的 WbcRobot 作为 wbc layer 放进栈中。WbcRobot 把命令（基座速度、动作片段、motion latent、笛卡尔目标、基座位姿、skill）转成参考，每个 tick 运行控制器（硬件上是一个线程，仿真中逐步推进），处理启动插值、命令超时和故障，并把手指等直通关节原样传递。Controller.step 依次运行 observe、forward（注入的 ONNX、TorchScript 或远程模型）和后处理，返回一个 JointTarget；hiwbc.load 根据 controller/robot profile 构建它，下面是 controllers/ 和 references/（ClipPlayer、行为）。可选的 python -m hiwbc.serve 在工作站上运行模型前向。WbcRobot 把所有关节的 PD 目标发给 hiRobot 的本体驱动，驱动与真机或 MuJoCo 通信；hiWBC 使用 hiRobot 的 register_layer、Action、Observation、DofMap、MotionClip 和运动学。](assets/architecture.png)

控制器计算 `(state, reference) -> joint targets`，不占有硬件。`WbcRobot` 是 hiWBC 向 hiRobot 注册的 `wbc` layer，
它每个 tick 在下层机器人上运行控制器，并把目标经过 hiRobot 的安全门发出去。核心概念见[架构](docs/architecture.zh-CN.md)。

## 统一接口

上层把带 `wbc` layer 的机器人当作普通的 hiRobot `Robot`：只发高层命令，不碰关节目标，也不碰 policy 输入。换机器人只改配置名。

| 组成 | 是什么 |
| --- | --- |
| `make_robot("<config>")`（hiRobot） | 打开配置里有 `wbc` layer 的机器人：自带配置（`hiwbc.robot_configs()`：`g1_sonic`、`g1_sonic_dex3`、`g1_unitree_loco`、`engineai_pm01_loco` 等），或自己的配置加上 `layers: [{type: wbc, profile: <controller>/<robot>}]` |
| [`WbcRobot(inner, profile)`](docs/api.zh-CN.md#wbcrobothirobot-layer) | 套在任意 hiRobot 机器人外面的 `wbc` layer；`action_modes`、`base_velocity_limits`、`direct_joints`、`send_action`、`hold`、`get_status`、`reset` |
| [命令](docs/guides/robot.zh-CN.md#3-命令)（`Action.mode`） | `BASE_VELOCITY`（`base_velocity` `[vx, vy, wz]`）、`BASE_POSE`（`base_target` `[x, y, yaw]`）、`CARTESIAN`（`ee_targets` 手部位姿）、`MOTION_LATENT`（`latent`）、`MOTION_CLIP`（`motion`，一个 `MotionClip`）；`action_modes` 列出当前控制器接受哪些 |
| Layer skill | `list_layer_skills()`、`run_layer_skill(name)`、`stop_layer_skill()`：`stand`，以及 checkpoint 里自带的动作 |
| [`hiwbc.load("<controller>/<robot>")`](docs/api.zh-CN.md#profile)、`profile_info` | 用训练时的取值和 checkpoint 构建控制器；`profile_info` 不加载就描述它 |
| [`Controller.step(state, reference)`](docs/api.zh-CN.md#controller) | layer 下面的接口约定：`ControllerState`、`Reference` → `JointTarget` |
| [`python -m hiwbc.serve`](docs/guides/robot.zh-CN.md#8-远程推理) | 在工作站上运行模型前向（`runtime: remote`） |

## 支持的控制器

| 机器人 | 控制器（自带配置：`vx` / `vy` / `wz` 范围） | 验证 |
| --- | --- | --- |
| Unitree G1 | `sonic`（`g1_sonic`：-0.8..1.0 / -0.5..0.5 / -1.0..1.0）、`unitree_loco`（`g1_unitree_loco`：同上，归一化）、`smooth_loco`、`amo_loco`、`asap_tracker`、`twist_tracker`、`beyondmimic_tracker`、`protomotions_tracker`、`kungfubot_tracker`、`supermimic`、`blinkmimic` / `xmimic`、`anchor` | 仿真；RoboJuDo 那几个上过真机 |
| 其他人形 | `engineai_loco`：众擎 PM01（`engineai_pm01_loco`：0.4..0.8 / 0 / -0.5..0.5）、T800（`engineai_t800_loco`：0..0.8 / 0 / -0.5..0.5）；`roboparty_loco`：Roboto Origin（`roboparty_rpo_loco`：-0.3..0.6 / -0.3..0.3 / -0.8..0.8）、RP1（`roboparty_rp1_loco`：-0.3..0.5 / -0.3..0.3 / -0.8..0.8）；`agile_loco`：Unitree H2（`unitree_h2_agile_loco`：-0.5..0.5 / -0.5..0.5 / -1.0..1.0） | 仿真 |
| 四足 | `unitree_loco`：Unitree Go2（`unitree_go2_loco`：-1.0..1.0 / -0.5..0.5 / -1.5..1.5；需要 hiRobot 支持 Go2） | 仿真 |
| 小型和轮式机器人 | `beni_loco`：Mondo Beni（`mondo_beni_loco`：-1.5..1.5 / 0 / -3.0..3.0）；`microduck_loco`：Pollen Microduck（`pollen_microduck_loco`：没有范围） | 仿真 |

范围（m/s、rad/s）取自各 profile 的 `velocity_limits`；"RoboJuDo 那几个上过真机"指 `unitree_loco`、`smooth_loco`、
`amo_loco` 和五个 `*_tracker` 之前在真机 G1 上跑过，走的是 RoboJuDo 而不是 hiWBC。policy、观测和参考见
[支持的控制器](docs/supported_controllers.zh-CN.md)。

## 仓库结构

<details>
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
│   ├── references/          # ClipPlayer：MotionClip -> 每个 tick 的参考（重采样、朝向、窗口）
│   ├── controllers/         # 与机器人无关的代码，每个控制器一个文件夹（用注册名）
│   │   ├── _tracker.py      # 四个 *_tracker 控制器的共享基类
│   │   ├── echo/            # 无依赖的桩：保持默认姿态
│   │   ├── unitree_loco/    # controller_unitree_loco.py：速度命令行走
│   │   ├── smooth_loco/  amo_loco/  microduck_loco/  beni_loco/  engineai_loco/  roboparty_loco/
│   │   ├── asap_tracker/  twist_tracker/  beyondmimic_tracker/  protomotions_tracker/  kungfubot_tracker/
│   │   ├── supermimic/  blinkmimic/  manager_policy/   # manager_policy：实验性，暂无文档
│   │   ├── anchor/          # controller_anchor.py：5 点目标 → token → 解码器
│   │   └── sonic/           # controller_sonic.py（编码器 → token → 解码器）+ planner_sonic.py
│   └── configs/             # 和具体机器人绑定的东西，随包安装
│       ├── <controller>/<robot>.py  # profile：训练时的数值 + checkpoint 加载（hiwbc.load）
│       │                    #   例如 sonic/unitree_g1.py：SONIC_G1（关节顺序 / 增益 / 动作缩放）
│       └── robots/*.yaml    # 带 wbc layer 的 hiRobot 配置（hiwbc.robot_configs()、make_robot("g1_sonic")）
├── tests/                   # pytest 测试集；policy 都是桩，不需要 GPU 或权重
├── examples/                # 可以复制的程序和机器人配置（不在安装的包里）
├── docs/
│   ├── supported_controllers.md  # 每个控制器：policy、观测、参考
│   ├── architecture.md      # 整体结构、核心概念和这棵目录树
│   ├── guides/              # 分步指南，附完整示例，按控制器类别划分
│   └── api.md               # 公开 API 参考（中文：api.zh-CN.md）
├── assets/                  # README 和文档的图片；controllers/：GIF，hiui/：截图
└── CHANGELOG.md             # 每个版本的变化（中文：CHANGELOG.zh-CN.md）
```

</details>

## 快速开始

**安装。** 核心依赖 numpy 和 hiRobot（pip 会从 PyPI 装上 hiRobot）；extras 补上 checkpoint 需要的依赖：

```bash
pip install hiwbc               # extras：torch（TorchScript）· onnx（ONNX，例如 SONIC），如 pip install 'hiwbc[onnx]'
# 从源码装：git clone https://github.com/humanoidintelligence/hiWBC.git && pip install -e './hiWBC[onnx]'
python -m hiwbc.setup g1_sonic   # 从上游装运行时、下载 checkpoint；先询问（--yes 不问）；--check、--dry-run、--json
```

**单独运行一个控制器。** 控制器是一个纯步进函数，所以不需要机器人也能运行，这里用桩前向函数代替权重：

```python
import numpy as np
from hiwbc import ControllerState, Reference, ReferenceKind, make_controller

n = 12  # 关节数，按 policy 训练时的顺序
ctrl = make_controller(
    "unitree_loco",
    num_actions=n,
    default_pos=np.zeros(n),
    forward_fn=lambda obs: np.zeros(n, dtype=np.float32),  # 代替 checkpoint
)
state = ControllerState(
    dof_pos=np.zeros(n), dof_vel=np.zeros(n),
    base_quat=np.array([0.0, 0.0, 0.0, 1.0]),  # [x, y, z, w]
    base_ang_vel=np.zeros(3),
)
target = ctrl.step(state, Reference(kind=ReferenceKind.VELOCITY, value=np.array([0.5, 0.0, 0.0])))
target.position  # (12,) PD 位置目标
```

checkpoint 在磁盘上时，profile 用训练时的取值构建控制器并加载 checkpoint：

```python
import hiwbc

ctrl = hiwbc.load("unitree_loco/unitree_g1", checkpoint_dir="RoboJuDo/assets/models/g1")
```

**作为 hiRobot 机器人运行。** hiWBC 自带 `g1_sonic`：一个 hiRobot 配置，MuJoCo G1 自由站在地面上，`wbc` layer
是 SONIC。它需要 hiRobot 的 `sim` extra、`onnx` extra，以及放在 `~/.cache/hiwbc/sonic` 下的 SONIC checkpoint
（[SONIC 指南](docs/guides/sonic.zh-CN.md#1-获取-checkpoint)）：

```python
import numpy as np
from hirobot import Action, ControlMode, make_robot

robot = make_robot("g1_sonic")
robot.connect()
walk = Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.array([0.4, 0.0, 0.0]))
for _ in range(250):      # 50 Hz 下 5 秒；在仿真中每次发送推进一个 tick
    robot.send_action(walk)
robot.hold()              # 站住
robot.disconnect()
```

G1 在 5 秒内向前走约 1.5 m，然后站住。换一个配置名，同样的循环就让另一台机器人走（`g1_unitree_loco`、
`engineai_t800_loco`、`mondo_beni_loco`、`unitree_go2_loco` 等）；它的速度范围看 `robot.base_velocity_limits`。在真机上，layer
运行自己的控制线程，最后一条命令之后 0.5 秒站住。

上面这些片段，以及远程推理配置和 BlinkMimic 配置，在 [`examples/`](examples/README.zh-CN.md) 里有可以直接运行的文件。

**在浏览器里查看。** hi 栈的网页界面 [hiUI](https://github.com/humanoidintelligence/hiUI) 能显示带 `wbc` layer
的机器人，并用键盘让它行走；它的命令和你自己的代码一样经过命令租约和安全门。装在已经有 hiWBC 的环境里（远程访问见 hiUI 的 README）：

```bash
git clone https://github.com/humanoidintelligence/hiUI.git && cd hiUI
pip install -e '.[camera]'
hiui --config g1_sonic                # 打开 http://127.0.0.1:8600/
```

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/hiui/overview-zh-dark.png"><img src="assets/hiui/overview-zh-light.png" alt="hiUI 首页，仿真 G1 运行 SONIC：3D 模型、基座姿态和关节、头部相机、行走控件"></picture>

## 下一步

| 想要 | 看 |
|---|---|
| 看接口约定是什么：`Controller`、`ControllerState`、`Reference`、`JointTarget` 和每个调用 | [API 参考](docs/api.zh-CN.md#顶层包) |
| 接上一个已发布的 policy：关节顺序、前向函数、增益、首次上电 | [指南](docs/guides/README.zh-CN.md)、[快速开始](docs/guides/getting_started.zh-CN.md) |
| 把控制器作为 hiRobot 机器人运行：模式、故障、状态、远程推理 | [作为 hiRobot 机器人运行](docs/guides/robot.zh-CN.md) |
| 运行真机 | [作为 hiRobot 机器人运行](docs/guides/robot.zh-CN.md#2-时间仿真与真机)、[快速开始](docs/guides/getting_started.zh-CN.md#7-首次上电) |
| 添加控制器、profile 或 checkpoint | [编写控制器](docs/api.zh-CN.md#编写控制器)、[贡献指南](CONTRIBUTING.md) |

## 联系方式

- [Peng Li](https://artpli.github.io): pengli.ds [at] gmail.com
- [Xipeng Qiu](https://xpqiu.github.io): xpqiu [at] fudan.edu.cn

## 引用

如果你在研究中使用了 hiWBC，请同时引用 hiWBC 和 RoboJuDo。hiWBC 建立在 RoboJuDo 的基础上：大部分内置控制器遵循
它的部署代码，并在 MuJoCo 中与它逐 tick 对比检查过。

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

## 致谢

内置控制器的观测布局遵循 [RoboJuDo](https://github.com/HansZ8/RoboJuDo) 中每个 policy 的部署代码。`sonic`
控制器遵循 NVIDIA [GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl)（Apache-2.0）中的
C++ 部署。hiWBC 不附带 SONIC 权重；已发布的 checkpoint 采用 NVIDIA Open Model License。`supermimic` 控制器遵循
[supermimic_deploy](https://github.com/KyrieYoung926/supermimic_deploy)（MIT）的推理代码，hiWBC 同样不附带
SuperMimic 权重。`anchor` 控制器遵循 Archon Robotics 的 [Anchor](https://github.com/ArchonRobotics/anchor)
（Apache-2.0）中的部署代码；hiWBC 不附带 Anchor 权重，权重采用 CC BY-NC 4.0（仅限非商用）。`blinkmimic` 控制器遵循 [BlinkMimic](https://github.com/fuyichen0725/blinkmimic)（MIT）的 policy 代码，它的
`xmimic` variant 遵循 [XMimic](https://github.com/nico-bohlinger/xmimic)（MIT；Bohlinger 和 Peters，"XMimic and
XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute"，[arXiv:2611.20452](https://arxiv.org/abs/2611.20452)）。
两者都不发布权重，在 LAFAN1（CC BY-NC-ND 4.0）上训出的 policy 只能用于非商业用途。policy 本身来自
[支持的控制器](docs/supported_controllers.zh-CN.md)中链接的项目。

## 许可证

[Apache License 2.0](LICENSE)。完整条款见 [LICENSE](LICENSE)。
