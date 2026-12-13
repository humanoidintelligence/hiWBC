"""EngineAI AMP walk observation layout and action mapping, pinned to the native SDK.

Layout from ``engineai_robotics_native_sdk`` ``src/runner/rl_lab/src/rl_lab_runner.cc``
(``CalculateObservation`` / ``CalculateMotorCommand``): five row-major (frames x width)
histories flattened term by term, oldest frame first, then the raw command. Distinct
per-slot values, so a block that moves fails on the index that moved. The ONNX tests
run when the exports are in the profile's model directory (``HIWBC_ENGINEAI_MODELS``,
default ``~/.cache/hiwbc/engineai``).
"""

from pathlib import Path

import numpy as np
import pytest

from hiwbc import ControllerState, Reference, ReferenceKind, available_controllers, make_controller
from hiwbc.configs.engineai_loco import engineai_pm01, engineai_t800
from hiwbc.configs.engineai_loco._common import ENGINEAI_MODELS
from hiwbc.controllers.engineai_loco import EngineAILocoController
from hiwbc.runtime import load_onnx_runner

MODELS = Path(ENGINEAI_MODELS).expanduser()
N = 23
H = 15
FRAME = 3 * N + 6


def _ctrl(robot=engineai_pm01.PM01, forward_fn=None, **kw) -> EngineAILocoController:
    return EngineAILocoController(
        num_actions=N, default_pos=robot.default_pos,
        forward_fn=forward_fn or (lambda obs: np.zeros(N, np.float32)),
        action_scale=robot.action_scale, joint_names=robot.joint_names,
        kp=robot.kp, kd=robot.kd, **kw)


def _state(pos, vel, gyro=(0.0, 0.0, 0.0), quat=(0.0, 0.0, 0.0, 1.0)) -> ControllerState:
    return ControllerState(dof_pos=np.asarray(pos, np.float32), dof_vel=np.asarray(vel, np.float32),
                           base_quat=np.asarray(quat, np.float32),
                           base_ang_vel=np.asarray(gyro, np.float32))


def _ref(cmd=(0.0, 0.0, 0.0)) -> Reference:
    return Reference(ReferenceKind.VELOCITY, value=np.asarray(cmd, np.float32))


def _tick(t, robot=engineai_pm01.PM01):
    """Tick ``t``'s state: every slot tagged with the tick and its index."""
    q0 = np.asarray(robot.default_pos, np.float32)
    pos = q0 + 0.001 * (np.arange(N) + 1) + t
    vel = 100.0 + np.arange(N) + 1000.0 * t
    gyro = (5.0 + t, 6.0 + t, 7.0 + t)
    return _state(pos, vel, gyro)


def test_registered_and_sizes():
    assert "engineai_loco" in available_controllers()
    ctrl = make_controller("engineai_loco", num_actions=N, default_pos=engineai_pm01.PM01.default_pos,
                           forward_fn=lambda o: np.zeros(N))
    assert ctrl.obs_dim == 1128 == H * FRAME + 3
    assert ctrl.control_dt == pytest.approx(0.01)
    assert ctrl.action_clip == 100.0


def test_first_tick_fills_every_frame_and_command_is_last():
    ctrl = _ctrl()
    obs = ctrl.observe(_tick(0), _ref((0.6, 0.0, -0.4)))
    assert obs.shape == (1128,)
    blocks = np.split(obs[:-3], np.cumsum([H * N, H * N, H * N, H * 3]))
    pos, vel, act, gyro, grav = (b.reshape(H, -1) for b in blocks)
    np.testing.assert_allclose(pos, np.tile(0.001 * (np.arange(N) + 1), (H, 1)), atol=1e-6)
    np.testing.assert_allclose(vel, np.tile(100.0 + np.arange(N), (H, 1)))
    np.testing.assert_allclose(act, 0.0)
    np.testing.assert_allclose(gyro, np.tile([5.0, 6.0, 7.0], (H, 1)))
    np.testing.assert_allclose(grav, np.tile([0.0, 0.0, -1.0], (H, 1)), atol=1e-6)
    np.testing.assert_allclose(obs[-3:], [0.6, 0.0, -0.4], atol=1e-6)   # unscaled, at the tail


def test_history_is_term_major_oldest_first():
    ctrl = _ctrl(forward_fn=lambda obs: np.full(N, 0.1 * (ctrl.k + 1), np.float32))
    for t in range(17):
        ctrl.k = t
        obs = ctrl.observe(_tick(t), _ref())
        ctrl._postprocess(ctrl.forward(obs))   # step() minus a second observe
    # Ticks 0..16 observed; the window holds ticks 2..16, oldest in row 0.
    pos, vel, act, gyro = (obs[o:o + H * w].reshape(H, w) for o, w in
                           ((0, N), (H * N, N), (2 * H * N, N), (3 * H * N, 3)))
    for row, t in enumerate(range(2, 17)):
        np.testing.assert_allclose(pos[row], 0.001 * (np.arange(N) + 1) + t, atol=1e-4)
        np.testing.assert_allclose(vel[row], 100.0 + np.arange(N) + 1000.0 * t)
        np.testing.assert_allclose(gyro[row], [5.0 + t, 6.0 + t, 7.0 + t])
        # tick t sees the action tick t-1 produced, 0.1 * t
        np.testing.assert_allclose(act[row], 0.1 * t, atol=1e-6)


def test_step_feeds_back_the_raw_action_and_reset_clears_history():
    raw = np.linspace(-1.0, 1.0, N).astype(np.float32)
    ctrl = _ctrl(forward_fn=lambda obs: raw)
    ctrl.step(_tick(0), _ref())
    obs = ctrl.observe(_tick(1), _ref())
    act = obs[2 * H * N:3 * H * N].reshape(H, N)
    np.testing.assert_allclose(act[:-1], 0.0)        # filled from tick 0, previous action 0
    np.testing.assert_allclose(act[-1], raw, atol=1e-6)
    ctrl.reset()
    obs = ctrl.observe(_tick(5), _ref())
    np.testing.assert_allclose(obs[2 * H * N:3 * H * N], 0.0)
    np.testing.assert_allclose(obs[:H * N].reshape(H, N)[0], 0.001 * (np.arange(N) + 1) + 5, atol=1e-4)


@pytest.mark.parametrize("robot", [engineai_pm01.PM01, engineai_t800.T800])
def test_target_is_default_plus_scaled_clipped_action(robot):
    raw = np.full(N, 150.0, np.float32)
    raw[::2] = 0.5
    ctrl = _ctrl(robot, forward_fn=lambda obs: raw)
    t = ctrl.step(_tick(0, robot), _ref())
    want = np.asarray(robot.default_pos) + np.asarray(robot.action_scale) * np.clip(raw, -100, 100)
    np.testing.assert_allclose(t.position, want, atol=1e-5)
    np.testing.assert_allclose(t.kp, robot.kp)
    np.testing.assert_allclose(t.kd, robot.kd)


def test_gravity_is_the_sdk_projection():
    w, x, y, z = 0.9, 0.1, -0.3, 0.2
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    obs = _ctrl().observe(_state(engineai_pm01.PM01.default_pos, np.zeros(N), quat=(x, y, z, w)), _ref())
    # -R^T e_z (rl_lab_runner.cc UpdateRobotBaseOrientation)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    g = obs[3 * H * N + 3 * H:3 * H * N + 6 * H].reshape(H, 3)
    np.testing.assert_allclose(g[-1], -R.T @ [0, 0, 1], atol=1e-6)


def test_profile_tables():
    pm, t8 = engineai_pm01.PM01, engineai_t800.T800
    for r in (pm, t8):
        assert len(r.joint_names) == len(r.default_pos) == len(r.action_scale) == len(r.kp) == len(r.kd) == N
    # rl_lab/default.yaml (PM01) and robots/t800.py, spot checks per group
    assert pm.joint_names[12] == "J12_WAIST_YAW" and t8.joint_names[12] == "J12_TORSO_YAW"
    assert pm.kp[:6] == (110.0, 70.0, 70.0, 110.0, 30.0, 30.0) and pm.kp[12] == 50.0
    assert t8.kp[:6] == (180.0, 100.0, 100.0, 180.0, 40.0, 40.0) and t8.kp[12] == 100.0
    assert t8.action_scale[13:18] == (0.2, 0.2, 0.05, 0.2, 0.05)
    assert pm.action_scale[13:18] == (0.2,) * 5
    assert pm.default_pos[14] == 0.15 and pm.default_pos[19] == -0.15 and pm.default_pos[16] == -0.25


def _profile_onnx(name):
    return pytest.mark.skipif(not (MODELS / name).is_file(), reason=f"no {name} in {MODELS}")


@pytest.mark.parametrize("profile, robot, name", [
    pytest.param("engineai_loco/engineai_pm01", engineai_pm01.PM01, "pm01_amp_walk.onnx",
                 marks=_profile_onnx("pm01_amp_walk.onnx")),
    pytest.param("engineai_loco/engineai_t800", engineai_t800.T800, "t800_amp_walk.onnx",
                 marks=_profile_onnx("t800_amp_walk.onnx")),
])
def test_onnx_contract_and_normaliser_agrees_with_the_layout(profile, robot, name):
    """The export's observation normaliser mean tells the layout apart from a shuffled one."""
    pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    from onnx import numpy_helper

    fn = load_onnx_runner(str(MODELS / name))
    obs = _ctrl(robot).observe(_tick(0, robot), _ref((0.6, 0.0, 0.0)))
    a = fn(obs)
    assert a.shape == (N,) and np.all(np.isfinite(a))
    mean = {i.name: numpy_helper.to_array(i) for i in onnx.load(str(MODELS / name)).graph.initializer}
    mean = mean["obs_normalizer._mean"].reshape(-1)
    grav = mean[3 * H * N + 3 * H:3 * H * N + 6 * H].reshape(H, 3)
    np.testing.assert_allclose(grav[:, 2], -1.0, atol=0.01)          # gravity block, every frame
    pos = mean[:H * N].reshape(H, N)
    assert np.all(pos[:, 3] > 0.1) and np.all(pos[:, 0] < -0.1)       # knee bent, hip pitched
    assert 0.5 < mean[-3] < 0.8 and abs(mean[-2]) < 1e-3              # vx command, vy 0, at the tail

    import hiwbc
    ctrl = hiwbc.load(profile, checkpoint_dir=str(MODELS))
    assert ctrl.joint_names == robot.joint_names
    t = ctrl.step(_tick(0, robot), _ref())
    assert t.position.shape == (N,) and np.all(np.isfinite(t.position))


def _hirobot_engineai_sim(config, body):
    """hiRobot's engineai_*_mujoco with its model staged, or a skip reason."""
    try:
        import mujoco  # noqa: F401
        from hirobot.loading.config import available_configs, load_config
    except ImportError as e:
        return f"no hirobot / mujoco ({e.name})"
    if f"robots/{config}" not in available_configs("robots"):
        return f"this hirobot has no {config}"
    mjcf = Path(load_config(f"body/engineai/{body}")["model"]["mjcf"])
    if not mjcf.expanduser().is_file():
        return f"no EngineAI model ({mjcf}; hirobot assets fetch engineai_{body})"
    return None


@pytest.mark.parametrize("config, body, profile, onnx_name, direct, z_stand", [
    ("engineai_pm01_mujoco", "pm01", "engineai_loco/engineai_pm01", "pm01_amp_walk.onnx",
     ([50.0], [0.3]), 0.81),
    ("engineai_t800_mujoco", "t800", "engineai_loco/engineai_t800", "t800_amp_walk.onnx",
     ([100.0, 100.0], [1.0, 1.0]), 1.00),
])
def test_stands_and_walks_on_hirobot_mujoco(config, body, profile, onnx_name, direct, z_stand):
    """Closed loop through WbcRobot on hiRobot's simulated robot: stand 2 s, then vx 0.5 for 3 s."""
    if not (MODELS / onnx_name).is_file():
        pytest.skip(f"no {onnx_name} in {MODELS}")
    skip = _hirobot_engineai_sim(config, body)
    if skip:
        pytest.skip(skip)
    from hirobot import Action, ControlMode, make_robot

    from hiwbc.robot import WbcRobot

    robot = WbcRobot(make_robot(config, sim={"realtime": False}), profile,
                     checkpoint_dir=str(MODELS), start_seconds=0.0,
                     direct_kp=direct[0], direct_kd=direct[1])
    robot.connect()
    try:
        x0 = robot.get_observation().base_position[0]
        tilt, zmin = 0.0, 2.0
        for vx, secs in ((0.0, 2.0), (0.5, 3.0)):
            for _ in range(round(secs / robot.dt)):
                robot.send_action(Action(mode=ControlMode.BASE_VELOCITY,
                                         base_velocity=np.array([vx, 0.0, 0.0])))
                o = robot.get_observation()
                x, y = o.base_orientation[:2]
                tilt = max(tilt, float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))))
                zmin = min(zmin, float(o.base_position[2]))
        assert robot.fault is None
        assert zmin > z_stand - 0.05, zmin       # 35 s run: min 0.798 (PM01), 0.975 (T800)
        assert tilt < 10.0, tilt                 # 35 s run: max 6.6 deg
        assert o.base_position[0] - x0 > 0.6     # ~0.36 / 0.47 m/s once walking
        vx_min = 0.4 if body == "pm01" else 0.0      # PM01 does not step off below vx 0.3
        assert robot.base_velocity_limits == ((vx_min, 0.8), (0.0, 0.0), (-0.5, 0.5))
    finally:
        robot.disconnect()
