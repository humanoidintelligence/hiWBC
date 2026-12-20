# 支持的控制器

[English](./supported_controllers.md) | **简体中文**

内置控制器按它们接收的命令分组。每个控制器都复现其 policy 训练时的观测布局，遵循
[RoboJuDo](https://github.com/HansZ8/RoboJuDo) 中的部署代码。观测字段的顺序关系到安全：给 policy 喂一个
顺序被打乱的观测，它就会用垃圾数据指挥机器人，所以测试固定了每一种布局。

**速度命令行走**：`ReferenceKind.VELOCITY`，`value = [vx, vy, wyaw]`：

| 控制器 | Policy | 观测 |
| --- | --- | --- |
| `unitree_loco` | [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)（步态）/ [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab)（`with_gait=False`）；Go2 上是 [robogauge](https://github.com/robogauge/code) 的 MoE-CTS（hiWBC 只在仿真里测过） | 角速度、投影重力、命令、关节位置 / 速度、上一个动作、步态相位 sin/cos |
| `smooth_loco` | [Smooth Humanoid Locomotion](https://github.com/zixuan417/smooth-humanoid-locomotion) | 步态 sin/cos、命令、角速度、roll / pitch、关节位置 / 速度、上一个动作、特权 latent 槽位、本体感知历史 |
| `amo_loco` | [AMO](https://github.com/OpenTeleVision/AMO) | 速度加上基座高度和躯干 yaw / pitch / roll（`value` 有 7 个元素）；一个 adapter MLP、一个 demo 项、本体感知历史，以及由 25 帧本体感知组成的第二个输入。观测 23 个 G1 关节，驱动其中 15 个 |
| `microduck_loco` | [Microduck](https://github.com/pollen-robotics/microduck)（Pollen Robotics 的 15 关节小鸭；[ONNX](https://huggingface.co/pollen-robotics/microduck-policies)） | 角速度、投影重力、关节位置 / 速度、上一步动作，命令加可选的头部和身体姿态；布局同机器人自带的 `obs.rs` |
| `beni_loco` | [Open-Beni](https://github.com/Mondo-Robotics/Open-Beni)（Mondo Robotics 的两轮轮腿 Beni；只用于仿真，真机自己平衡） | 机身和头部陀螺、投影重力、命令 `vx, wz`、关节位置 / 速度、上一步动作、身体姿态和云台命令；GRU，100 Hz，轮子用速度控制 |
| `engineai_loco` | [engineai_rl_lab](https://github.com/engineai-robotics/engineai_rl_lab)（众擎 PM01 和 T800 人形，AMP 行走；众擎原生 SDK 的 `RlLabRunner` 部署） | 关节位置 / 速度、上一步动作、陀螺、投影重力各 15 帧（按项排，最早的在前），再接命令 `vx, vy, wz`；1128 维输入，23 关节，100 Hz |
| `roboparty_loco` | [RoboParty](https://github.com/Roboparty) 的 Roboto Origin（23 关节）和 RP1（28 关节）；[ONNX](https://github.com/Roboparty/roboparty_inference)，GPL-3.0，由 `python -m hiwbc.setup` 从上游下载 | 角速度、投影重力、命令、关节位置 / 速度、上一步动作；堆叠 3 或 10 帧（robolab 训练时的布局） |
| `agile_loco` | [WBC-AGILE](https://github.com/nvidia-isaac/WBC-AGILE)（NVIDIA；Unitree H2，31 关节；只用于仿真）；LEAPP bundle [`nvidia/agile_wbc_unitree_h2`](https://huggingface.co/nvidia/agile_wbc_unitree_h2)，NVIDIA Open Model License | 角速度、基座四元数、命令 `vx, vy, wz`、全部 31 个关节的位置 / 速度；输入和关节顺序由 bundle 的 YAML 给出，ONNX 输出 5 步历史，每拍送回。用 bundle 的 kp / kd 驱动腿和腰 roll / pitch（14 个） |

**参考动作跟踪**：`ReferenceKind.MOTION_FRAMES`，各项放在 `frames` 中：

| 控制器 | Policy | 参考项（`frames`） |
| --- | --- | --- |
| `asap_tracker` | [ASAP](https://github.com/LeCAR-Lab/ASAP) | 无；动作固化在 checkpoint 中，由内部的相位时钟推进 |
| `twist_tracker` | [TWIST](https://github.com/YanjieZe/TWIST) | `mimic_target` |
| `beyondmimic_tracker` | [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking) | `command`、`motion_anchor_ori_b`，除非 `without_state_estimator=True`，否则还有 `motion_anchor_pos_b` 和 `base_lin_vel` |
| `protomotions_tracker` | [ProtoMotions](https://github.com/NVlabs/ProtoMotions) | `task_obs` |
| `kungfubot_tracker` | [KungfuBot / PBHC](https://github.com/TeleHuman/PBHC) | `anchor_ref_rot`、`next_step_ref_motion`、`future_motion_*`；模型有三个输入，所以 `observe` 返回一个 tuple |
| `supermimic` | SuperMimic，非官方复现（[supermimic_deploy](https://github.com/KyrieYoung926/supermimic_deploy)，Unitree G1） | `goal`：来自 `goal_features` 的 `(T, 68)` 未来目标帧；`SuperMimicController.from_bundle(assets_dir)` 加载 bundle 中的 `config.json` 和 `policy.onnx` |
| `blinkmimic` | [BlinkMimic](https://github.com/fuyichen0725/blinkmimic)（Unitree G1；`.pt`，或训练进单个动作的 `.onnx` 导出文件） | `goal`：`(10, 73)` 接下来的参考帧，以及 `ref_root_quat`；BlinkMimic 不发布权重，checkpoint 需要自己训 |
| `blinkmimic`（`xmimic` variant） | [XMimic](https://github.com/nico-bohlinger/xmimic)（Unitree G1；`.npz`），BlinkMimic 的 JAX 重写 | 同 `blinkmimic`；XMimic 也不发布权重 |

**通用 motion token**：`ReferenceKind.LATENT` 或 `ReferenceKind.MOTION_FRAMES`：

| 控制器 | Policy | 参考 |
| --- | --- | --- |
| `sonic` | [GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl)（Unitree G1；`default`、`low_latency`、`sonic_v1_1`） | `LATENT`：一个 64 维 motion token，例如来自 VLA。`MOTION_FRAMES`：用于 `g1`、`teleop`（VR 三点）或 `smpl` 编码器模式的未来帧，由编码器转成 token。`VELOCITY`：经过 NVIDIA 的行走 planner，可以附带手部目标 |
| `anchor` | [Anchor 1](https://github.com/ArchonRobotics/anchor)（Unitree G1；variant `reference`、`reconstructed`；权重 CC BY-NC 4.0，仅限非商用） | `MOTION_FRAMES`：`sparse_pos` `(T, 5, 3)` 和 `sparse_quat` `(T, 5, 4)`（xyzw），骨盆、两腕、两踝在世界系的位姿；关节空间的 `MotionClip` 经 FK 转换。`LATENT`：64 维 token，只有 `reconstructed` variant 接受 |

SONIC 由两个模型组成：编码器把参考映射为 motion token，解码器把 token 加上 10 个 tick 的本体感知历史映射为
关节动作。`sonic` 遵循 NVIDIA C++ 部署的观测布局，以及每个已发布 checkpoint 的 `observation_config.yaml`。
它为每个目标返回部署中的逐关节 PD 增益。`SonicController.from_onnx(decoder_path, encoder_path)` 加载已发布的
ONNX 文件（需要 `onnx` extra）。为了按速度命令行走，`sonic/unitree_g1` profile 像 NVIDIA 的部署一样，加入同一
发布中的运动学 planner（规划器）：planner 根据命令预测下半身的动作，SONIC 跟踪它。

Anchor 也分编码器和解码器两段，基于 GEAR-SONIC 构建。它的参考是 5 个点（骨盆、两腕、两踝），解码器还读这 5 个点的
跟踪误差。`reference` variant 用 5 点目标提供这个误差；`reconstructed` variant 只从 token 读，所以只有它接受单独的
token（`LATENT`）。Anchor 自己的部署在 `reference` 模式下也会拒绝没有目标的 token。Anchor 仓库里的 9 条离线录制
（Apache-2.0）随 profile 作为行为提供。

跟踪器读取当前 tick 的参考项。`ClipPlayer`（`hiwbc.references`）把 hiRobot 的 `MotionClip` 转成 `sonic`、
`twist_tracker`、`supermimic` 和 `blinkmimic` 需要的这些项；ASAP 和 BeyondMimic 的 checkpoint，以及 BlinkMimic
的 ONNX 导出文件，把训练进去的动作作为行为（behavior）播放。`kungfubot_tracker` 和 `protomotions_tracker` 也接受动作片段：它们的 profile 用 hiRobot 的
运动学计算需要正向运动学的项（KungfuBot 的关键身体部位位置、H2H 的模仿观测）。

`echo` 是一个不依赖任何东西的桩，接受所有参考类型，返回默认姿态。它不需要模型就能端到端地检验接口约定。

[指南](guides/README.zh-CN.md)展示了如何用已发布的 checkpoint 运行每个控制器：
[入门](guides/getting_started.zh-CN.md)、[行走](guides/locomotion.zh-CN.md)、
[动作跟踪](guides/motion_tracking.zh-CN.md)、[SONIC](guides/sonic.zh-CN.md)，以及
[把控制器作为 hiRobot 机器人运行](guides/robot.zh-CN.md)。它们的参数在 MuJoCo 中与 RoboJuDo（SONIC：
NVIDIA 的 C++ 部署）逐 tick 对比检查过。
