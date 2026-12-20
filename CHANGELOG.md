# Changelog

User-facing changes in each hiWBC release, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Before 0.1.0, any
release may change the API incompatibly; such changes are listed under
"Removed" or "Changed" and marked **breaking**.

## [0.0.10] - 2026-12-20

A walking policy for the Unitree Go2, a G1 config with two Dex3-1 hands, and
`Action.gripper` passed through `WbcRobot`. Needs hiRobot 0.0.18 or later.

### Added

- Profile `unitree_loco/unitree_go2` and shipped config `unitree_go2_loco`: robogauge's
  MoE-CTS walking policies on the Unitree Go2 in MuJoCo, variants `default` and `fast`.
  `velocity_limits`: `default` vx ±2.0, vy ±1.0, wz ±2.0; `fast` vx -2.0..3.0, vy ±0.5,
  wz ±2.0. `BASE_POSE` and `hold()` work. `python -m hiwbc.setup unitree_go2_loco` fetches
  the weights. It needs hiRobot 0.0.18 or later (`unitree_go2_mujoco`).
  Simulation only.
- `unitree_loco` option `history_fill`: `"zeros"` (default, unchanged) or `"first"`, which
  fills the history with the first frame after a reset, as IsaacLab deploy code does.
- `profile_info()` returns `locomotion`: how a walking variant starts from standstill,
  measured in hiRobot's MuJoCo. `start_speed` gives the lowest `|vx|`, `|vy|`, `|wz|` that
  gets it moving, and `turn_in_place` whether it turns without walking. Filled in for
  `engineai_loco` (PM01, T800 `default`), `roboparty_loco` (RPO, RP1 `default`),
  `agile_loco/unitree_h2`, `microduck_loco/pollen_microduck`, `sonic/unitree_g1`,
  `unitree_loco/unitree_g1` and `beni_loco/mondo_beni` (their `default` variants); the
  table is in the locomotion guide.
- Microduck guide: from standstill it does not start on a turn below |wz| 1.0 rad/s
  (the guide said any turn started it).
- Shipped config `g1_sonic_dex3`: SONIC on the MuJoCo G1 with two Dex3-1 hands. SONIC
  drives the 29 body joints; the 14 finger joints are direct joints, moved with
  `joint_names` + `joint_target` in the same action as `CARTESIAN` or `BASE_VELOCITY`.
- `WbcRobot` passes `Action.gripper` to the inner robot on every tick until it changes.
  An action with only `gripper` keeps the current command. On hiRobot's Dex3 hands
  (hiRobot 0.0.18 or later) a direct command that covers all of a hand's joints drops that
  hand's held gripper value, so the hand follows whichever command came last.

### Changed

- README gallery: a `unitree_go2_loco` GIF (Go2 walking in MuJoCo) took the place of
  `roboparty_loco`.

## [0.0.9] - 2026-12-18

hiWBC is on PyPI (`pip install hiwbc`). New controllers `anchor` (G1, five-point
tracking) and `agile_loco` (NVIDIA's WBC-AGILE walking on the Unitree H2), and a
shipped Microduck config. Needs hiRobot 0.0.17 or later.

### Added

- hiWBC is on PyPI: `pip install hiwbc` (extras as before, e.g.
  `pip install 'hiwbc[onnx]'`). The README and the getting-started guide install
  from there.

- The `anchor` controller and the `anchor/unitree_g1` profile: Archon Robotics'
  Anchor 1 on the 29-DoF G1. It tracks five points (pelvis, wrists, ankles) given in
  `reference.frames` (`sparse_pos`, `sparse_quat`), a joint-space motion clip
  (through FK), or one of Anchor's nine offline recordings, played as behaviors.
  Variants `reference` (default) and `reconstructed`; only `reconstructed` takes a bare
  64-d token (`LATENT`). The weights are CC BY-NC 4.0, non-commercial use only, and
  come as a tarball: `python -m hiwbc.setup anchor/unitree_g1` prints the commands to
  download and unpack them, and downloads the recordings (Apache-2.0) itself.
- The `agile_loco` controller and the `agile_loco/unitree_h2` profile: NVIDIA's
  WBC-AGILE velocity policy on the Unitree H2 (31 joints), run from its LEAPP bundle
  (`nvidia/agile_wbc_unitree_h2`, NVIDIA Open Model License; hiWBC ships no weights).
  It drives the legs and waist roll / pitch with the gains the policy returns each
  tick; the other 17 joints are held as direct joints. Simulation only, shipped as
  the hiRobot config `unitree_h2_agile_loco`; `python -m hiwbc.setup
  unitree_h2_agile_loco` fetches the bundle. See docs/guides/locomotion.md.
- Shipped hiRobot config `pollen_microduck_loco`: Pollen's Microduck walking with
  `microduck_loco/pollen_microduck` (velstand) on hiRobot's `pollen_microduck_mujoco`.

### Changed

- **breaking**: needs hiRobot 0.0.17 or later (`hirobot>=0.0.17`), for
  `unitree_h2_mujoco`, which `unitree_h2_agile_loco` builds on.
- hiApp is renamed hiUI (`humanoidintelligence/hiUI`) in the README and docs.
- README gallery: `protomotions_tracker` left the wall; `anchor` joined it after
  `xmimic`.

### Fixed

- `python -m hiwbc.setup`: for a file that only ships inside an archive, it prints how
  to unpack it instead of a `curl -o` that would save the archive under the file's name.

## [0.0.8] - 2026-12-13

One command to get a profile's runtime and checkpoints (`python -m hiwbc.setup`),
a docs site built from `docs/`, and a new package layout: one folder per
controller, everything bound to a robot under `hiwbc/configs/`. Still needs
hiRobot 0.0.15 or later.

### Changed

- **breaking**: the package layout. Each controller is a folder named as it is
  registered, `hiwbc/controllers/<name>/controller_<name>.py`, with no robot's
  values in it; everything bound to a robot is in `hiwbc/configs/` (the profiles,
  and the robot configs in `hiwbc/configs/robots/`). `from hiwbc import ...`,
  `hiwbc.load`, `hiwbc.robot_configs()`, every profile name and every
  `make_robot` config name are unchanged. Module paths that moved:
  - `hiwbc.controllers.unitree` → `hiwbc.controllers.unitree_loco`; likewise
    `smooth`, `amo`, `microduck`, `beni`, `engineai`, `roboparty` → `*_loco`,
    `asap`, `twist`, `beyondmimic`, `protomotions`, `kungfubot` → `*_tracker`.
    `echo`, `sonic`, `supermimic`, `blinkmimic`
    keep their names.
  - `hiwbc.controllers.sonic_planner` → `hiwbc.controllers.sonic.planner_sonic`.
  - BlinkMimic's G1 values (`G1_DEFAULT_POS`, `G1_ACTION_SCALE`, `G1_KP`,
    `G1_KD`, `G1_EFFORT`, `G1_ARMATURE`, `NATURAL_FREQ`, `DAMPING_RATIO`,
    `BLINKMIMIC_JOINT_NAMES`) → `hiwbc.configs.blinkmimic.unitree_g1`;
    `SUPERMIMIC_JOINT_NAMES` → `hiwbc.configs.supermimic.unitree_g1`. The two
    controllers take the joint order as a required `joint_names` argument;
    `obs_dim(n)` / `goal_dim(n)` / `frame_dim(n)` replace the fixed `OBS_DIM` /
    `GOAL_DIM` / `FRAME_DIM` / `NUM_JOINTS` constants. BlinkMimic's
    re-export of `SUPERMIMIC_JOINT_NAMES` is gone.
  - SONIC's G1 VR points: `VR_3POINT_DEFAULT_POS`, `VR_3POINT_DEFAULT_QUAT`,
    `VR_3POINT_BODIES`, `VR_3POINT_OFFSETS` → `G1_VR_3POINT_*` in
    `hiwbc.configs.sonic.unitree_g1` (`VR_3POINT_NAMES` stays). `SonicRobotConfig`
    gains `vr_3point_defaults` (set in `SONIC_G1`), and `vr_3point()` takes
    `default_pos` and `default_quat` as keyword arguments.
  - `BeyondMimicTrackerController` takes the waist chain as `waist_axes`
    (default `()`, base orientation used as the torso's); the G1 profile passes
    `G1_WAIST_AXES` from `hiwbc.configs.beyondmimic_tracker.unitree_g1`.
  - Beni's `ACTION_SCALE`, `WHEELS`, `BODY_POSE_RANGE`, `BODY_POSE_DEFAULT` and
    the ramp steps (`VX_STEP`, `WZ_STEP`) → `hiwbc.configs.beni_loco.mondo_beni`;
    `BeniLocoController` takes them as required arguments, plus `joint_names` and
    `obs_joint_names`, from which it derives what `OBS_OF_ACTION` was (removed).
  - `hiwbc.examples` and `hiwbc.hirobot_configs` are gone: `robot_configs()` is
    in `hiwbc.configs` (still exported from `hiwbc`). The `hirobot.configs`
    entry point is now `hiwbc.configs`; an editable install needs
    `pip install -e .` again to pick it up.
- `profile_info()` now fills `missing_files` for every shipped profile except
  `echo/default`. Before, the G1 trackers, `smooth_loco`, `amo_loco`,
  `supermimic` and `blinkmimic` returned `None`. It lists the checkpoint files
  `load()` would open that are not on disk.
- RoboParty's policies: `python -m hiwbc.setup roboparty_loco/rpo` (or
  `roboparty_loco/rp1`) downloads them from `roboparty_inference` into
  `~/.cache/hiwbc/roboparty`. The 0.0.7 notes said hiWBC does not download them.
  They are still GPL-3.0 and still not shipped or re-hosted by hiWBC.

### Added

- `python -m hiwbc.setup TARGET`: checks and fills in what a profile
  (`sonic/unitree_g1`) or a shipped robot config (`g1_sonic`) needs. It installs
  the Python runtime (onnxruntime, torch, mujoco) and downloads checkpoints from
  each upstream's own URL, pinned and sha256-checked. Files with no direct
  download (SuperMimic's Google Drive export, BlinkMimic, which you train
  yourself) get instructions instead. The robot's MJCF is left to
  `hirobot assets fetch`, and SDKs and permissions to `hirobot setup`. It asks
  before installing (`--yes` skips); `--check` and `--dry-run` change nothing;
  `--all` covers every profile and variant; `--json` prints a report in the
  same schema as `hirobot setup`. Exit status 0 ready, 1 missing, 2 bad
  arguments.
- `hiwbc.runtime.read_onnx_metadata(path)`: an ONNX file's custom metadata and
  its input and output shapes (needs the `onnx` extra).
- A docs site built from `docs/` (Jekyll, Just the Docs) with English and
  Chinese pages; the `docs` workflow builds it, checks every internal link and,
  when the repository turns Pages on, publishes it to GitHub Pages.
- `examples/` in the source tree and the sdist (not the wheel): a controller
  stepped with a stub forward, SONIC walking the simulated G1, a script that
  walks any shipped config, a remote-inference config and a BlinkMimic config.
  The guides point to these files.
- Architecture diagram updated for the controller folders and the robots other
  than G1.

## [0.0.7] - 2026-12-12

Three more robot families: Mondo Robotics' Beni, EngineAI's PM01 and T800, and
RoboParty's Roboto Origin (RPO) and RP1, each with its own walking policy and a
shipped hiRobot config. Needs hiRobot 0.0.15 or later.

### Added

- `beni_loco` controller and the `beni_loco/mondo_beni` profile, for Mondo
  Robotics' two-wheeled legged Beni. It runs the GRU policy Open-Beni ships
  (variants `default` = `policy.onnx`, `best`; copy into `~/.cache/hiwbc/beni`
  or set `HIWBC_BENI_MODELS`) at 100 Hz, with optional `extra["body_pose"]` and
  `extra["head_yaw"]` commands. The wheels are velocity-driven. Simulation only:
  the real Beni balances itself and takes no joint commands.
- `engineai_loco` controller and the `engineai_loco/engineai_pm01` and
  `engineai_loco/engineai_t800` profiles, for EngineAI's PM01 and T800. They run
  engineai_rl_lab's AMP walking policies (ONNX exports you download into
  `~/.cache/hiwbc/engineai`, or set `HIWBC_ENGINEAI_MODELS`) at 100 Hz, with the
  head joints as direct joints. They turn while walking, not in place.
- `roboparty_loco` controller and the `roboparty_loco/rpo` (variants `default`,
  `amp`) and `roboparty_loco/rp1` (`default`, `rough`) profiles, for RoboParty's
  Roboto Origin (23 joints) and RP1 (28). The policies are GPL-3.0 and hiWBC does
  not ship or download them: get them from `roboparty_inference` into
  `~/.cache/hiwbc/roboparty`, or set `HIWBC_ROBOPARTY_MODELS`.
- Shipped hiRobot configs `mondo_beni_loco`, `engineai_pm01_loco`,
  `engineai_t800_loco`, `roboparty_rpo_loco` and `roboparty_rp1_loco`: each robot
  in MuJoCo with its walking policy as the `wbc` layer (`hiwbc.robot_configs()`,
  or `make_robot("<name>")`). RP1's model is not in hirobot-assets: clone
  `rp1_description` into `~/.cache/hirobot/assets/roboparty/rp1_description`, or
  point the config at a clone with an override.
- `JointTarget.velocity`: an optional per-joint velocity target, sent as hiRobot's
  `Action.joint_velocity`. A controller that sets it says
  `sends_joint_velocity = True`, and `WbcRobot` then refuses a robot that takes no
  `Action.joint_velocity`.
- `load_onnx_runner(..., state={"h_in": "h_out"})` carries a recurrent model's
  state from call to call; `Controller.reset()` sets it back to zeros.
- `profile_info` and `WbcRobot.base_velocity_limits` give each new walking
  profile's tested speed range. Known limits: PM01 does not step off below
  vx 0.3 m/s, so its range is vx 0.4 to 0.8. RP1 `default` waits about 2.5 s
  before its first step at vx 0.3 (1.1 s at 0.35, 0.5 s at 0.5) and does not
  step off forward below 0.3.
- README gallery: `beni_loco`, `engineai_loco` and `roboparty_loco` GIFs, and a
  More tile linking to the supported controllers.

### Changed

- **breaking**: needs hiRobot 0.0.15 or later (was 0.0.13), which adds the
  `mondo_beni_mujoco`, `engineai_pm01_mujoco`, `engineai_t800_mujoco`,
  `roboparty_rpo_mujoco` and `roboparty_rp1_mujoco` robots, their assets, and
  `Action.joint_velocity`.
- `velocity_limits` takes any per-axis `(min, max)` with `min <= max`. Before,
  `min` had to be at most 0 and `max` at least 0. A `min` above 0 says smaller
  non-zero commands do not move the robot; 0 still means stand.
- `WbcRobot` refuses an embodiment with no joints (a base that takes
  `BASE_VELOCITY` directly, such as hiRobot's `mondo_beni_real`), with a
  `ValueError` that says so.
- README gallery: `smooth_loco` and `amo_loco` left the wall to make room;
  the last row shows the robots other than G1.

## [0.0.6] - 2026-12-11

A second robot: `microduck_loco` walks Pollen Robotics' Microduck with the
policies Pollen ships. Needs hiRobot 0.0.13 or later.

### Added

- `microduck_loco` controller and the `microduck_loco/pollen_microduck`
  profile, for Pollen Robotics' 15-joint Microduck (not a G1). It builds the
  61-value observation of the robot's own daemon and runs Pollen's ONNX
  policies (variants `default` = `velstand.onnx`, `walking`, `stand`; download
  from Hugging Face `pollen-robotics/microduck-policies` into
  `~/.cache/hiwbc/microduck`, or set `HIWBC_MICRODUCK_MODELS`). Optional
  `extra["head_pose"]` and `extra["body_pose"]` commands. Runs on hiRobot's
  `pollen_microduck_mujoco`; not yet tested on the real robot.
- README gallery: a `microduck_loco` GIF.

### Changed

- **breaking**: needs hiRobot 0.0.13 or later (was 0.0.9), which adds the
  `pollen_microduck` and `pollen_microduck_mujoco` robots and their assets
  (`hirobot assets fetch pollen_microduck`).
- README shortened: controller tables moved to `docs/supported_controllers.md`;
  architecture text, core concepts and the repository tree to
  `docs/architecture.md`; Add a new controller to the API reference's Writing a
  controller. Quick start runs the shipped `g1_sonic` config and shows hiApp.
  The title has a 👋, and the Chinese README has a Chinese title, authors and
  affiliations.

## [0.0.5] - 2026-12-08

`BASE_POSE` behaves better when walking to a goal: a watchdog, standing when
odometry drops out, turning toward a goal behind, and no restart right after
arriving. Needs hiRobot 0.0.9 or later, as before.

### Changed

- **breaking**: `BASE_POSE` now stands when the goal is not resent for
  `goto_timeout_s` (new layer option, default 1.0 s), with `command.done`
  False. Before, a goal sent once was walked to until reached. Resend it each
  step, as with `BASE_VELOCITY`, or set `goto_timeout_s: null` for the old
  behavior.
- When `base_position` stops arriving during a `BASE_POSE`, the robot now
  stands instead of faulting and damping, and `BASE_POSE` leaves
  `action_modes` until it comes back.
- After arriving, a resent goal within 2× `pos_tol` and 2× `yaw_tol` of where
  the robot stands keeps it standing with `done` True, instead of walking off
  again for a few centimetres of drift.
- The shipped `g1_sonic` config sets `goto: {pos_tol: 0.15, min_vy: 0.5}`:
  SONIC drifts while standing, and barely steps sideways below about 0.35 m/s.

### Added

- `BASE_POSE` turns in place toward a goal farther than `turn_dist` (0.5 m)
  and more than `turn_angle` (π/2) off the heading, until within `turn_until`
  (0.3 rad), then walks forward; it no longer walks backwards to a far goal.
- `goto` key `min_vy` (default 0): nearer than `turn_dist`, a mostly sideways
  command slower than this is raised to it.
- `get_status().extra["wbc"]` keys `goto_stop` (`"timeout"`,
  `"no_base_position"` or `None`) and `turning`.
- README links the companion projects (hiRobot, hiVLA, hiTool, hiAgent, hiApp).

## [0.0.4] - 2026-11-28

Ready-made robot configs and controller descriptions for front ends such as
hiApp. Needs hiRobot 0.0.9 or later.

### Changed

- **breaking**: needs hiRobot 0.0.9 or later (was 0.0.7). From 0.0.9 a `wbc`
  layer on a part keeps ticking in simulation when an action leaves its part
  out, and hiRobot finds hiWBC's robot configs by name.

### Added

- `hiwbc.profile_info(profile, options=None)`: description, variant, driven
  joints, velocity limits and missing checkpoint files of a profile, without
  loading a checkpoint. `sonic/unitree_g1` and `unitree_loco/unitree_g1` fill
  every field (`register_profile(..., info=...)`); others give the description.
- Robot configs shipped in the package, each a free-standing MuJoCo G1 with a
  `wbc` layer: `g1_sonic` and `g1_unitree_loco`. hiWBC registers them under
  hiRobot's `hirobot.configs` entry point, so `make_robot("g1_sonic")` and
  `defaults: [robots/g1_sonic]` find them by name; `hiwbc.robot_configs()`
  returns name -> path.
- `WbcRobot.base_velocity_limits`: per-axis `(min, max)` of `base_velocity`
  the profile was tested at, for scaling a joystick (not enforced). Set from the
  new `Controller` argument `velocity_limits`; the `sonic/unitree_g1` (with
  planner) and `unitree_loco/unitree_g1` `default` profiles give
  `((-0.8, 1.0), (-0.5, 0.5), (-1.0, 1.0))`, each axis walked without falling
  on the free MuJoCo G1.
- A `BASE_VELOCITY`, `MOTION_LATENT` or `CARTESIAN` action with only
  `joint_names` + `joint_target` (no `base_velocity`, `latent` or `ee_targets`)
  moves the direct joints and leaves the reference and its timeout unchanged.

## [0.0.3] - 2026-11-27

The `blinkmimic` controller runs BlinkMimic and XMimic tracking policies on the
G1. Needs hiRobot 0.0.7 or later and Python 3.10 or later.

### Changed

- **breaking**: needs Python 3.10 or later (was 3.9).
- **breaking**: needs hiRobot 0.0.7 or later (was 0.0.5). hiRobot 0.0.7 moved
  the G1 model to `~/.cache/hirobot/assets/unitree_ros/...` (`hirobot assets
  fetch unitree_g1`); the default `mjcf` of the `kungfubot_tracker` and
  `protomotions_tracker` profiles now points there. Pass `mjcf=` to use a
  model elsewhere.

### Added

- **`blinkmimic` controller** (profile `blinkmimic/unitree_g1`): runs
  [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) (PyTorch) policies
  on the 29-DoF Unitree G1. It follows SuperMimic's method but is not
  compatible with `supermimic`. Variants: `default` (BlinkMimic `.pt`, read
  with the `torch` extra) and `onnx` (BlinkMimic's single-motion ONNX export,
  played as a behavior named after the export's motion, needs the `onnx`
  extra; loading fails if its metadata differs from BlinkMimic's G1 values).
  Takes `goal` and `ref_root_quat` frames or a `joint` motion clip
  (`ClipPlayer`, `MOTION_CLIP`).
- **XMimic policies** through the `xmimic` variant of `blinkmimic/unitree_g1`:
  [XMimic](https://github.com/nico-bohlinger/xmimic) (JAX,
  [arXiv:2611.20452](https://arxiv.org/abs/2611.20452)) is a rewrite of
  BlinkMimic with the same policy interface. Reads its `ckpt_*.npz` with numpy
  only, bf16 matmuls by default (`precision`); `self_check` compares a runner
  with the test actions stored in the checkpoint.
- Neither BlinkMimic nor XMimic publishes weights: train one with the upstream
  repository and point `checkpoint=` at it. Policies trained on LAFAN1 are for
  non-commercial use only. Run in simulation only.

## [0.0.2] - 2026-11-14

Follows hiRobot 0.0.5's skill renames. Needs hiRobot 0.0.5 or later.

### Changed

- **breaking**: needs hiRobot 0.0.5 or later (was 0.0.3). hiRobot 0.0.5
  renamed its skill methods: `list_robot_skills()` / `run_robot_skill()` /
  `stop_robot_skill()` now list and run every skill (the wbc layer's `stand`
  and behaviors, then the vendor's), and the vendor robot's own skills are
  `list_onboard_skills()`. `WbcRobot` checks `has_onboard_skills` when it
  connects. The robot guide and the API reference use the new names.
- The README has a doc index next to the language switch, and the line under
  the hardware photos is gone.
- Author order: Zihan Zhuang before Yifei Zhang (`pyproject.toml`, BibTeX).

## [0.0.1] - 2026-11-12

First public release. Needs hiRobot 0.0.3 or later.

### Added

- **Controller contract**: `Controller` turns `ControllerState` (joint
  positions and velocities, base orientation and angular velocity) plus a
  `Reference` into a `JointTarget` (PD position target with per-joint gains).
  A controller is a pure step with no hardware I/O; the model forward is
  injected, so observations are tested with a stub and no weights. A
  `Reference` is a velocity command (`VELOCITY`), reference-motion frames
  (`MOTION_FRAMES`) or a motion latent (`LATENT`).
- **11 built-in controllers**, each reproducing the observation layout its
  policy was trained with:
  - velocity locomotion: `unitree_loco` (unitree_rl_gym / unitree_rl_lab),
    `smooth_loco` (Smooth Humanoid Locomotion), `amo_loco` (AMO);
  - motion tracking: `asap_tracker` (ASAP), `twist_tracker` (TWIST),
    `beyondmimic_tracker` (BeyondMimic), `protomotions_tracker`
    (ProtoMotions), `kungfubot_tracker` (KungfuBot / PBHC), `supermimic`
    (unofficial SuperMimic reproduction);
  - universal motion token: `sonic` (GEAR-SONIC: `default`, `low_latency`,
    `sonic_v1_1`), with NVIDIA's kinematic planner for velocity commands;
  - `echo`, a dependency-free stub for testing the contract.
- **Profiles** (`hiwbc.load("<controller>/<robot>", variant=...)`): the values
  each Unitree G1 checkpoint was trained with (joint order, gains, default
  pose, scales), kept apart from the controller code. Checkpoint variants are
  profile variants; behaviors baked into ASAP and BeyondMimic checkpoints are
  listed per profile.
- **Checkpoint loading**: `load_torchscript_runner` and `load_onnx_runner`
  behind the optional `torch` and `onnx` extras. hiWBC does not ship weights;
  the guides say where to download each one.
- **hiRobot layer** (`layers: [{type: wbc, profile: ...}]` in a robot config):
  the robot takes `BASE_VELOCITY`, `BASE_POSE`, `CARTESIAN`, `MOTION_LATENT`
  and `MOTION_CLIP` commands instead of joint targets. The layer runs the
  controller at the control rate, ramps to the default pose before handing
  over, stands when commands stop or time out, damps on any fault, and reports
  command progress in `RobotStatus.command`.
- **Motion clips**: `ClipPlayer` turns a hiRobot `MotionClip` into reference
  terms for `sonic`, `twist_tracker`, `supermimic`, `kungfubot_tracker` and
  `protomotions_tracker`.
- **Remote inference**: `python -m hiwbc.serve` runs the model forward on a
  workstation while the control loop, observation and safety checks stay on
  the robot; a forward that misses `remote_timeout_s` damps the robot. The
  service has no authentication; use it on a trusted network.
- **Guides** in English and Simplified Chinese: getting started, locomotion,
  motion tracking, SONIC, and running a controller as a hiRobot robot.
- This release has been run in simulation only. The controllers that follow
  RoboJuDo match it tick for tick in MuJoCo (we ran those policies on a real
  robot earlier through RoboJuDo); `sonic` matches NVIDIA's C++ deployment and
  `supermimic` matches supermimic_deploy.

[0.0.10]: https://github.com/humanoidintelligence/hiWBC/compare/v0.0.9...v0.0.10
[0.0.9]: https://github.com/humanoidintelligence/hiWBC/compare/v0.0.8...v0.0.9
[0.0.8]: https://github.com/humanoidintelligence/hiWBC/compare/v0.0.7...v0.0.8
[0.0.7]: https://github.com/humanoidintelligence/hiWBC/compare/v0.0.6...v0.0.7
[0.0.6]: https://github.com/humanoidintelligence/hiWBC/compare/v0.0.5...v0.0.6
[0.0.5]: https://github.com/humanoidintelligence/hiWBC/compare/v0.0.4...v0.0.5
[0.0.4]: https://github.com/humanoidintelligence/hiWBC/compare/v0.0.3...v0.0.4
[0.0.3]: https://github.com/humanoidintelligence/hiWBC/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/humanoidintelligence/hiWBC/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/humanoidintelligence/hiWBC/releases/tag/v0.0.1
