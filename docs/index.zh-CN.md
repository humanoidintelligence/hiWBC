# hiWBC：人形机器人的统一全身控制层

[English](./index.md) | **简体中文** · [GitHub](https://github.com/humanoidintelligence/hiWBC) · [更新日志](../CHANGELOG.zh-CN.md)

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

![hiWBC 架构：hiAgent 调用 hiRobot 的 Robot；make_robot 把 hiWBC 的 WbcRobot 作为 wbc layer 放进栈中。WbcRobot 把命令转成参考，每个 tick 运行控制器，把所有关节的 PD 目标发给 hiRobot 的本体驱动，驱动与真机或 MuJoCo 通信。](../assets/architecture.png)

> [!WARNING]
> **状态：早期开发中。** API 尚不稳定，随时可能变动。
>
> **真机安全。** 受软件控制的机器人可能伤人，也可能损坏自身。在硬件上运行之前，请仔细阅读这些文档，以及
> hiRobot 中你的机器人的[设置指南](https://github.com/humanoidintelligence/hiRobot/tree/main/docs/setup)。
> 这一版只在仿真中运行过；只有 [RoboJuDo](https://github.com/HansZ8/RoboJuDo) 部署的 policy 上过真机，是之前通过
> RoboJuDo 跑的（见[支持的控制器](supported_controllers.zh-CN.md)）。
> 先在仿真中调试到能用，再一步步转到真机：先只读，再把机器人吊在龙门架上用低增益
> 运行，急停放在手边，机器人够得着的范围内不站人。`wbc` layer 的启动插值、超时站住和故障阻尼
> （[指南](guides/robot.zh-CN.md)）都代替不了龙门架和急停。

## 安装

核心依赖 numpy 和 hiRobot（pip 会从 PyPI 装上 hiRobot）；extras 补上 checkpoint 需要的依赖：

```bash
pip install hiwbc               # extras：torch（TorchScript）· onnx（ONNX，例如 SONIC），如 pip install 'hiwbc[onnx]'
# 从源码装：git clone https://github.com/humanoidintelligence/hiWBC.git && pip install -e './hiWBC[onnx]'
python -m hiwbc.setup g1_sonic   # 从上游装运行时、下载 checkpoint；先询问（--yes 不问）；--check、--dry-run、--json
```

## 快速开始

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
（[SONIC 指南](guides/sonic.zh-CN.md#1-获取-checkpoint)）：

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
`engineai_t800_loco`、`mondo_beni_loco` 等）；它的速度范围看 `robot.base_velocity_limits`。
接下来看[快速开始指南](guides/getting_started.zh-CN.md)。

## 页面

| 页面 | 内容 |
| --- | --- |
| [支持的控制器](supported_controllers.zh-CN.md) | 每个控制器：policy、机器人、观测、参考、验证状态 |
| [指南](guides/README.zh-CN.md) | 按控制器类别的分步指南，从 checkpoint 到第一个控制 tick |
| [快速开始](guides/getting_started.zh-CN.md) | 控制循环、关节顺序、前向函数、首次上电 |
| [速度命令行走](guides/locomotion.zh-CN.md) | `unitree_loco`、`smooth_loco`、`amo_loco`、`engineai_loco`、`roboparty_loco`、`microduck_loco`、`beni_loco`、`agile_loco` |
| [参考动作跟踪](guides/motion_tracking.zh-CN.md) | 各 `*_tracker`、`supermimic`、`blinkmimic`、`anchor` |
| [SONIC](guides/sonic.zh-CN.md) | NVIDIA 的行为基础模型：token、动作帧、行走 planner |
| [作为 hiRobot 机器人运行](guides/robot.zh-CN.md) | `wbc` layer：命令、故障、状态、远程推理 |
| [架构](architecture.zh-CN.md) | 控制器、profile、`wbc` layer，以及它们和 hiRobot 的关系 |
| [API 参考](api.zh-CN.md) | 每个类型、参数和观测项 |
