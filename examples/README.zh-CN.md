# 示例

[English](./README.md) | 简体中文

可以照着复制的小程序和机器人配置。它们在源码树和 sdist 里，不在安装的包里。`pip install -e .` 之后在仓库根目录运行。
hiWBC 随包的机器人配置由 `hiwbc.robot_configs()` 列出，按名字打开（`make_robot("g1_sonic")`）；示例也按名字引用它们。

| 示例 | 做什么 | 需要 |
|---|---|---|
| [`step_controller.py`](step_controller.py) | 用桩前向函数步进 `unitree_loco`：不要机器人，不要权重 | 核心安装 |
| [`g1_sonic_walk.py`](g1_sonic_walk.py) | 仿真 G1 上的 SONIC：先往前走，再用 `BASE_POSE` 回到起点 | hiRobot 的 `sim` extra、`onnx` extra、`python -m hiwbc.setup g1_sonic` |
| [`sim_walk.py`](sim_walk.py) | 按速度指令走任一随包配置（`--list` 列出） | 该配置的 extra 和文件（`python -m hiwbc.setup <config>`） |
| [`g1_sonic_remote.yaml`](g1_sonic_remote.yaml) | `g1_sonic`，模型前向在 `python -m hiwbc.serve` 服务端上跑 | 一台有 SONIC checkpoint 的服务端 |
| [`g1_blinkmimic.yaml`](g1_blinkmimic.yaml) | 你的 BlinkMimic checkpoint 在站立的 G1 上播放 `MOTION_CLIP` | `torch` extra、你训练的 policy |

## 准备

```bash
pip install -e '.[onnx]'           # pip 找不到 hiRobot 时先装它，带 sim extra
hirobot assets fetch unitree_g1    # G1 的 MJCF（unitree_ros）
python -m hiwbc.setup g1_sonic     # SONIC checkpoint 下到 ~/.cache/hiwbc/sonic；--check 只检查
```

```bash
python examples/step_controller.py
python examples/g1_sonic_walk.py
python examples/sim_walk.py --list
python examples/sim_walk.py --config g1_unitree_loco --vx 0.5
```

## 远程推理

`g1_sonic_remote.yaml` 把控制循环留在机器人上，模型调用发到服务端。在服务端（需要同样的 checkpoint）：

```bash
python -m hiwbc.serve --profile sonic/unitree_g1 --host 0.0.0.0 --port 5555
```

把 YAML 里的 `endpoint` 改成服务端的地址（hiRobot 不展开配置里的环境变量），然后
`make_robot("examples/g1_sonic_remote.yaml")`。这个服务没有认证，只在可信的有线网络上用
（[机器人指南第 8 节](../docs/guides/robot.zh-CN.md#8-远程推理)）。

## BlinkMimic

`g1_blinkmimic.yaml` 加载 `~/.cache/hiwbc/blinkmimic/policy.pt`；把 `checkpoint` 改成你的 policy。
按[动作跟踪指南](../docs/guides/motion_tracking.zh-CN.md#blinkmimic)给它发片段。
