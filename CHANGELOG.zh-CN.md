# 更新日志

每个 hiWBC 版本用户看得到的变化，新的在上面。格式参照
[Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。0.1.0 之前任何版本都可能有不兼容的接口改动，
这类改动列在"移除"或"变更"下，并标 **不兼容**。

## [0.0.7] - 2026-12-12

新增三类机器人：Mondo Robotics 的 Beni、众擎的 PM01 和 T800、RoboParty 的 Roboto Origin（RPO）和 RP1，每类都有
自己的行走 policy 和自带的 hiRobot 配置。需要 hiRobot 0.0.15 或更高版本。

### 新增

- `beni_loco` 控制器和 `beni_loco/mondo_beni` profile，用于 Mondo Robotics 的双轮足机器人 Beni。它以 100 Hz 运行
  Open-Beni 自带的 GRU policy（variant `default` 即 `policy.onnx`、`best`；复制到 `~/.cache/hiwbc/beni`，或者设置
  `HIWBC_BENI_MODELS`），可以用 `extra["body_pose"]` 和 `extra["head_yaw"]` 发命令。轮子按速度驱动。只用于仿真：
  Beni 真机自己平衡，不接受关节命令。
- `engineai_loco` 控制器和 `engineai_loco/engineai_pm01`、`engineai_loco/engineai_t800` 两个 profile，用于众擎的
  PM01 和 T800。它们以 100 Hz 运行 engineai_rl_lab 的 AMP 行走 policy（自己下载 ONNX 导出文件到
  `~/.cache/hiwbc/engineai`，或者设置 `HIWBC_ENGINEAI_MODELS`），头部关节作为直接关节。能边走边转，不能原地转。
- `roboparty_loco` 控制器和 `roboparty_loco/rpo`（variant `default`、`amp`）、`roboparty_loco/rp1`（`default`、
  `rough`）两个 profile，用于 RoboParty 的 Roboto Origin（23 关节）和 RP1（28 关节）。这些 policy 是 GPL-3.0，
  hiWBC 不附带也不下载：从 `roboparty_inference` 取到 `~/.cache/hiwbc/roboparty`，或者设置 `HIWBC_ROBOPARTY_MODELS`。
- 自带 hiRobot 配置 `mondo_beni_loco`、`engineai_pm01_loco`、`engineai_t800_loco`、`roboparty_rpo_loco` 和
  `roboparty_rp1_loco`：MuJoCo 里的这几台机器人，`wbc` 层是各自的行走 policy（`hiwbc.robot_configs()`，或者
  `make_robot("<名字>")`）。RP1 的模型不在 hirobot-assets 里：把 `rp1_description` clone 到
  `~/.cache/hirobot/assets/roboparty/rp1_description`，或者用 override 把配置指向你的 clone。
- `JointTarget.velocity`：可选的每关节速度目标，作为 hiRobot 的 `Action.joint_velocity` 发出。设置它的控制器声明
  `sends_joint_velocity = True`，这时 `WbcRobot` 拒绝不接受 `Action.joint_velocity` 的机器人。
- `load_onnx_runner(..., state={"h_in": "h_out"})` 在调用之间保留循环模型的状态；`Controller.reset()` 把它清零。
- `profile_info` 和 `WbcRobot.base_velocity_limits` 给出每个新行走 profile 测试过的速度范围。已知的限制：PM01 在
  vx 0.3 m/s 以下不起步，所以它的范围是 vx 0.4 到 0.8。RP1 `default` 在 vx 0.3 时要等约 2.5 s 才迈第一步（0.35 时
  1.1 s，0.5 时 0.5 s），vx 低于 0.3 不向前起步。
- README 照片墙加了 `beni_loco`、`engineai_loco` 和 `roboparty_loco` 的动图，以及一个链到支持的控制器的 More 格。

### 变更

- **不兼容**：需要 hiRobot 0.0.15 或更高版本（原为 0.0.13）。0.0.15 加了 `mondo_beni_mujoco`、
  `engineai_pm01_mujoco`、`engineai_t800_mujoco`、`roboparty_rpo_mujoco` 和 `roboparty_rp1_mujoco` 这几个机器人、
  它们的资产，以及 `Action.joint_velocity`。
- `velocity_limits` 接受任何满足 `min <= max` 的每轴 `(min, max)`。以前要求 `min` 不大于 0、`max` 不小于 0。
  `min` 大于 0 表示比它小的非零命令走不起来；0 仍表示站住。
- `WbcRobot` 拒绝没有关节的本体（直接接受 `BASE_VELOCITY` 的底盘，比如 hiRobot 的 `mondo_beni_real`），报
  `ValueError` 说明原因。
- README 照片墙：`smooth_loco` 和 `amo_loco` 移出，腾出位置；最后一行是 G1 以外的机器人。

## [0.0.6] - 2026-12-11

支持第二种机器人：`microduck_loco` 用 Pollen 自带的 policy 让 Pollen Robotics 的 Microduck 行走。需要 hiRobot
0.0.13 或更高版本。

### 新增

- `microduck_loco` 控制器和 `microduck_loco/pollen_microduck` profile，用于 Pollen Robotics 的 15 关节 Microduck
  （不是 G1）。它按机器人自带守护进程的格式组 61 维观测，运行 Pollen 的 ONNX policy（variant `default` 即
  `velstand.onnx`、`walking`、`stand`；从 Hugging Face 的 `pollen-robotics/microduck-policies` 下载到
  `~/.cache/hiwbc/microduck`，或者设置 `HIWBC_MICRODUCK_MODELS`）。可以用 `extra["head_pose"]` 和
  `extra["body_pose"]` 发命令。能在 hiRobot 的 `pollen_microduck_mujoco` 上运行；还没在真机上测试。
- README 照片墙加了 `microduck_loco` 的动图。

### 变更

- **不兼容**：需要 hiRobot 0.0.13 或更高版本（原为 0.0.9）。0.0.13 加了 `pollen_microduck` 和
  `pollen_microduck_mujoco` 两个机器人和它们的资产（`hirobot assets fetch pollen_microduck`）。
- README 精简：控制器表格移到 `docs/supported_controllers.md`；架构说明、核心概念和仓库结构移到
  `docs/architecture.md`；"添加新控制器"移到 API 参考的"编写控制器"。快速开始运行自带的 `g1_sonic` 配置，并介绍
  hiApp。标题加了 👋，中文 README 用中文标题、中文作者和单位。

## [0.0.5] - 2026-12-08

`BASE_POSE` 走向目标时更稳：加了看门狗，里程计中断时站住，目标在身后时先转身，到达后不会马上重新走。
和上一版一样需要 hiRobot 0.0.9 或更高版本。

### 变更

- **不兼容**：`BASE_POSE` 的目标超过 `goto_timeout_s`（新的 layer 选项，默认 1.0 s）没有重发时，机器人
  站住，`command.done` 为 False。以前发一次目标就会一直走到为止。像 `BASE_VELOCITY` 一样每步重发，
  或者设 `goto_timeout_s: null` 恢复以前的行为。
- `BASE_POSE` 途中 `base_position` 不再到达时，机器人现在站住，而不是进入故障并阻尼；`BASE_POSE` 会从
  `action_modes` 中去掉，直到 `base_position` 恢复。
- 到达之后，重发的目标如果在机器人当前站位的 2× `pos_tol` 和 2× `yaw_tol` 以内，机器人继续站着，
  `done` 为 True，不会因为几厘米的漂移又走起来。
- 包里带的 `g1_sonic` 配置设了 `goto: {pos_tol: 0.15, min_vy: 0.5}`：SONIC 站立时会漂移，
  低于约 0.35 m/s 时几乎不侧移。

### 新增

- 目标离机器人超过 `turn_dist`（0.5 m）且偏离朝向超过 `turn_angle`（π/2）时，`BASE_POSE` 先原地转向目标，
  转到 `turn_until`（0.3 rad）以内再向前走；不再倒着走向远处的目标。
- `goto` 的新键 `min_vy`（默认 0）：离目标不到 `turn_dist` 时，以侧移为主、又慢于它的命令会提到这个速度。
- `get_status().extra["wbc"]` 新增 `goto_stop`（`"timeout"`、`"no_base_position"` 或 `None`）和 `turning`。
- README 加了配套项目（hiRobot、hiVLA、hiTool、hiAgent、hiApp）的链接。

## [0.0.4] - 2026-11-28

给 hiApp 这类前端用的现成机器人配置和控制器说明。需要 hiRobot 0.0.9 或更高版本。

### 变更

- **不兼容**：需要 hiRobot 0.0.9 或更高版本（原为 0.0.7）。从 0.0.9 起，action 没提到某个 part 时，
  这个 part 上的 `wbc` layer 在仿真里照样 tick；hiRobot 也能按名字找到 hiWBC 的机器人配置。

### 新增

- `hiwbc.profile_info(profile, options=None)`：profile 的说明、variant、驱动的关节、速度上限和缺的
  checkpoint 文件，不加载 checkpoint。`sonic/unitree_g1` 和 `unitree_loco/unitree_g1` 每个字段都给
  （`register_profile(..., info=...)`）；其他 profile 只给说明。
- 包里自带的机器人配置，每个都是自由站立的 MuJoCo G1 加 `wbc` layer：`g1_sonic` 和 `g1_unitree_loco`。
  hiWBC 把它们登记在 hiRobot 的 `hirobot.configs` entry point 下，所以 `make_robot("g1_sonic")` 和
  `defaults: [robots/g1_sonic]` 能按名字找到；`hiwbc.robot_configs()` 返回名字 -> 路径。
- `WbcRobot.base_velocity_limits`：profile 测试过的 `base_velocity` 每个轴的 `(min, max)`，给摇杆换算用
  （不强制）。来自 `Controller` 的新参数 `velocity_limits`；`sonic/unitree_g1`（带 planner）和
  `unitree_loco/unitree_g1` 的 `default` profile 设为 `((-0.8, 1.0), (-0.5, 0.5), (-1.0, 1.0))`，
  每个轴都在自由站立的 MuJoCo G1 上走过、没倒。
- 只带 `joint_names` + `joint_target` 的 `BASE_VELOCITY`、`MOTION_LATENT` 或 `CARTESIAN` action
  （没有 `base_velocity`、`latent` 或 `ee_targets`）只动 direct 关节，参考和它的超时不变。

## [0.0.3] - 2026-11-27

`blinkmimic` 控制器在 G1 上运行 BlinkMimic 和 XMimic 的跟踪 policy。需要 hiRobot 0.0.7 或更高版本，以及 Python 3.10 或更高版本。

### 变更

- **不兼容**：需要 Python 3.10 或更高版本（原为 3.9）。
- **不兼容**：需要 hiRobot 0.0.7 或更高版本（原为 0.0.5）。hiRobot 0.0.7 把 G1 模型移到了
  `~/.cache/hirobot/assets/unitree_ros/...`（`hirobot assets fetch unitree_g1`）；`kungfubot_tracker` 和
  `protomotions_tracker` profile 的默认 `mjcf` 现在指向那里。模型放在别处时传 `mjcf=`。

### 新增

- **`blinkmimic` 控制器**（profile `blinkmimic/unitree_g1`）：在 29 自由度 Unitree G1 上运行
  [BlinkMimic](https://github.com/fuyichen0725/blinkmimic)（PyTorch）的 policy。沿用 SuperMimic 的方法，但与
  `supermimic` 不兼容。variant：`default`（BlinkMimic `.pt`，需要 `torch` extra 读文件）和 `onnx`（BlinkMimic
  导出的单动作 ONNX，作为以导出动作命名的行为播放，需要 `onnx` extra；元数据与 BlinkMimic 的 G1 值不同时加载失败）。
  接收 `goal` 和 `ref_root_quat` 帧，或一个 `joint` 动作片段（`ClipPlayer`、`MOTION_CLIP`）。
- **XMimic policy**，经 `blinkmimic/unitree_g1` 的 `xmimic` variant：
  [XMimic](https://github.com/nico-bohlinger/xmimic)（JAX，[arXiv:2611.20452](https://arxiv.org/abs/2611.20452)）
  是 BlinkMimic 的重写，policy 接口相同。只用 numpy 读它的 `ckpt_*.npz`，默认 bf16 matmul（`precision`）；
  `self_check` 用 checkpoint 里存的测试动作检查 runner。
- BlinkMimic 和 XMimic 都不发布权重：用上游仓库训一个，把 `checkpoint=` 指向它。在 LAFAN1 上训出的 policy
  只能用于非商业用途。只在仿真中运行过。

## [0.0.2] - 2026-11-14

跟上 hiRobot 0.0.5 的 skill 改名。需要 hiRobot 0.0.5 或更高版本。

### 变更

- **不兼容**：需要 hiRobot 0.0.5 或更高版本（原来是 0.0.3）。hiRobot 0.0.5 改了 skill 方法的名字：
  `list_robot_skills()` / `run_robot_skill()` / `stop_robot_skill()` 现在列出和运行所有 skill（wbc layer 的
  `stand` 和行为，再加厂商的），厂商机器人自带的 skill 改叫 `list_onboard_skills()`。`WbcRobot` 连接时检查
  `has_onboard_skills`。机器人指南和 API 参考改用新名字。
- README 在语言切换旁边加了文档索引，硬件照片下面那行说明去掉了。
- 作者顺序：Zihan Zhuang 排在 Yifei Zhang 前面（`pyproject.toml`、BibTeX）。

## [0.0.1] - 2026-11-12

首个公开版本。需要 hiRobot 0.0.3 或更高版本。

### 新增

- **控制器接口约定**：`Controller` 把 `ControllerState`（关节位置和速度、基座姿态和角速度）加上一个
  `Reference` 变成 `JointTarget`（PD 位置目标，带每个关节的增益）。控制器是一步纯计算，不碰硬件；
  模型前向是注入的，所以观测用桩函数测试，不需要权重。`Reference` 是速度命令（`VELOCITY`）、
  参考动作帧（`MOTION_FRAMES`）或动作隐变量（`LATENT`）。
- **11 个内置控制器**，每个都复现其 policy 训练时的观测布局：
  - 速度命令行走：`unitree_loco`（unitree_rl_gym / unitree_rl_lab）、`smooth_loco`（Smooth Humanoid
    Locomotion）、`amo_loco`（AMO）；
  - 动作跟踪：`asap_tracker`（ASAP）、`twist_tracker`（TWIST）、`beyondmimic_tracker`（BeyondMimic）、
    `protomotions_tracker`（ProtoMotions）、`kungfubot_tracker`（KungfuBot / PBHC）、`supermimic`
    （SuperMimic 的非官方复现）；
  - 通用 motion token：`sonic`（GEAR-SONIC：`default`、`low_latency`、`sonic_v1_1`），速度命令经
    NVIDIA 的运动学 planner；
  - `echo`：不依赖任何包的桩控制器，用来测试接口约定。
- **Profile**（`hiwbc.load("<controller>/<robot>", variant=...)`）：每个 Unitree G1 checkpoint 训练时
  用的值（关节顺序、增益、默认姿态、缩放），和控制器代码分开放。checkpoint 的不同版本是 profile 的
  variant；ASAP 和 BeyondMimic checkpoint 里自带的动作按 profile 列出。
- **加载 checkpoint**：`load_torchscript_runner` 和 `load_onnx_runner`，分别需要可选的 `torch` 和
  `onnx` extra。hiWBC 不分发权重，指南里写了每个权重去哪下载。
- **hiRobot 层**（机器人配置里写 `layers: [{type: wbc, profile: ...}]`）：机器人接受 `BASE_VELOCITY`、
  `BASE_POSE`、`CARTESIAN`、`MOTION_LATENT` 和 `MOTION_CLIP` 命令，不再接关节目标。这一层按控制频率
  运行控制器，交接前先过渡到默认姿态，命令停止或超时就站住，任何故障都进阻尼，并在
  `RobotStatus.command` 里报告命令进度。
- **动作片段**：`ClipPlayer` 把 hiRobot 的 `MotionClip` 变成 `sonic`、`twist_tracker`、`supermimic`、
  `kungfubot_tracker` 和 `protomotions_tracker` 要的参考项。
- **远程推理**：`python -m hiwbc.serve` 在工作站上跑模型前向，控制循环、观测和安全检查留在机器人上；
  前向超过 `remote_timeout_s` 没返回，机器人就进阻尼。该服务没有身份认证，只在可信网络上用。
- **指南**，中英两版：快速开始、行走、动作跟踪、SONIC，以及把控制器作为 hiRobot 机器人运行。
- 这个版本只在仿真里跑过。沿用 RoboJuDo 的控制器在 MuJoCo 里和 RoboJuDo 逐 tick 一致（这些 policy
  以前经 RoboJuDo 在真机上跑过）；`sonic` 和 NVIDIA 的 C++ 部署一致，`supermimic` 和 supermimic_deploy 一致。

[0.0.7]: https://github.com/humanoidintelligence/hiWBC/compare/v0.0.6...v0.0.7
[0.0.6]: https://github.com/humanoidintelligence/hiWBC/compare/v0.0.5...v0.0.6
[0.0.5]: https://github.com/humanoidintelligence/hiWBC/compare/v0.0.4...v0.0.5
[0.0.4]: https://github.com/humanoidintelligence/hiWBC/compare/v0.0.3...v0.0.4
[0.0.3]: https://github.com/humanoidintelligence/hiWBC/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/humanoidintelligence/hiWBC/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/humanoidintelligence/hiWBC/releases/tag/v0.0.1
