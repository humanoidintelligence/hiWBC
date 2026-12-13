"""Beni observation layout and action mapping, pinned to Mondo-Robotics/Open-Beni.

Layout from ``beni_velocity_flat_env_cfg.py`` ``POLICY_OBSERVATION_LAYOUT`` (the browser
runtime ``web/game/physics.mjs`` ``observation()`` builds the same); distinct per-slot
values, so a block that moves fails on the index that moved. No checkpoint needed; the
ONNX tests run when ``policy.onnx`` is in the profile's model directory
(``HIWBC_BENI_MODELS``, default ``~/.cache/hiwbc/beni``).
"""

from pathlib import Path

import numpy as np
import pytest

from hiwbc import ControllerState, Reference, ReferenceKind, available_controllers, make_controller
from hiwbc.configs.beni_loco.mondo_beni import (
    ACTION_SCALE,
    BENI_MODELS,
    BODY_POSE_DEFAULT,
    BODY_POSE_RANGE,
    DEFAULT_POS,
    JOINT_NAMES,
    KD,
    KP,
    OBS_JOINT_NAMES,
    VX_STEP,
    WHEELS,
    WZ_STEP,
)
from hiwbc.controllers.beni_loco import BeniLocoController
from hiwbc.runtime import load_onnx_runner

POLICIES = Path(BENI_MODELS).expanduser()

_PROFILE_KW = {
    "action_scale": ACTION_SCALE, "wheels": WHEELS,
    "vx_step": VX_STEP, "wz_step": WZ_STEP,
    "body_pose_range": BODY_POSE_RANGE, "body_pose_default": BODY_POSE_DEFAULT,
}


def _ctrl(forward_fn=lambda obs: np.zeros(7, dtype=np.float32), **kw) -> BeniLocoController:
    return BeniLocoController(default_pos=DEFAULT_POS, forward_fn=forward_fn,
                              joint_names=JOINT_NAMES, obs_joint_names=OBS_JOINT_NAMES,
                              kp=KP, kd=KD, **_PROFILE_KW, **kw)


# Observation-order default (L1 R1 head_yaw L2 R2 LW RW).
OBS_DEFAULT = [0.3, 0.3, 0.0, 0.5, 0.5, 0.0, 0.0]


def _state(pos=None, vel=None, quat=(0.0, 0.0, 0.0, 1.0), gyro=(0.0, 0.0, 0.0),
           head=(0.0, 0.0, 0.0)) -> ControllerState:
    return ControllerState(
        dof_pos=np.asarray(OBS_DEFAULT if pos is None else pos, dtype=np.float32),
        dof_vel=np.zeros(7, dtype=np.float32) if vel is None else np.asarray(vel, dtype=np.float32),
        base_quat=np.asarray(quat, dtype=np.float32),
        base_ang_vel=np.asarray(gyro, dtype=np.float32),
        extra={"head_angular_velocity": np.asarray(head, dtype=np.float32)})


def _ref(twist=(0.0, 0.0, 0.0), **extra) -> Reference:
    return Reference(ReferenceKind.VELOCITY, value=np.asarray(twist, dtype=np.float32), extra=extra)


def test_registered():
    assert "beni_loco" in available_controllers()
    ctrl = make_controller("beni_loco", default_pos=DEFAULT_POS, forward_fn=lambda o: np.zeros(7),
                           joint_names=JOINT_NAMES, obs_joint_names=OBS_JOINT_NAMES, **_PROFILE_KW)
    assert ctrl.num_actions == 7
    assert ctrl.control_dt == pytest.approx(0.01)   # 0.002 s x decimation 5


@pytest.mark.parametrize("variant", ["default", "best"])
def test_velocity_limits_are_the_measured_range_without_vy(variant):
    from hiwbc import profile_info

    limits = profile_info("beni_loco/mondo_beni", {"variant": variant})["velocity_limits"]
    assert limits == ((-1.5, 1.5), (0.0, 0.0), (-3.0, 3.0))


def test_every_slot_lands_where_the_layout_puts_it():
    ctrl = _ctrl()
    pos = [d + 0.01 * (j + 1) for j, d in enumerate(OBS_DEFAULT)]
    vel = [1.0 + j for j in range(7)]
    ctrl._last_action = -(1.0 + np.arange(7, dtype=np.float32))
    ctrl._command = np.array([0.4, -0.7], np.float32)        # already ramped up
    obs = ctrl.observe(_state(pos, vel, gyro=(1.0, 2.0, 3.0), head=(7.0, 8.0, 9.0)),
                       _ref((0.4, 5.0, -0.7), body_pose=(0.05, -0.05, 0.12), head_yaw=0.3))
    want = [1.0, 2.0, 3.0,                       # 0..3 body gyro
            0.0, 0.0, -1.0,                      # 3..6 gravity, upright
            0.4, 0.0, -0.7]                      # 6..9 vx, 0 (vy ignored), wz
    want += [0.01 * (j + 1) for j in range(5)]  # 9..14 L1 R1 head_yaw L2 R2 minus default
    want += [1.0 + j for j in range(7)]          # 14..21 velocities, wheels included
    want += [-(1.0 + j) for j in range(7)]       # 21..28 previous action
    want += [0.05, -0.05, 0.12, 0.3, 1.0]        # 28..33 body pose, gimbal yaw + enable
    want += [7.0, 8.0, 9.0]                      # 33..36 head gyro
    want += [0.0] * 4                            # 36..40 no jump
    np.testing.assert_allclose(obs, want, atol=1e-6)


def test_defaults_match_the_browser_runtime():
    obs = _ctrl().observe(_state(), _ref())
    np.testing.assert_allclose(obs[28:33], [0.0, 0.0, 0.11, 0.0, 1.0])


def test_body_pose_is_clipped_to_the_trained_range():
    obs = _ctrl().observe(_state(), _ref(body_pose=(1.0, -1.0, 0.5)))
    np.testing.assert_allclose(obs[28:31], [0.1, -0.1, 0.12], atol=1e-6)


def test_gravity_matches_physics_mjs():
    w, x, y, z = 0.9, 0.1, -0.3, 0.2
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    obs = _ctrl().observe(_state(quat=(x, y, z, w)), _ref())
    np.testing.assert_allclose(
        obs[3:6], [2 * (w * y - x * z), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y))], atol=1e-6)


def test_command_ramps_like_physics_mjs():
    ctrl = _ctrl()
    seen = [ctrl.observe(_state(), _ref((0.1, 0.0, -0.2)))[[6, 8]] for _ in range(5)]
    np.testing.assert_allclose(seen[0], [0.03, -0.06], atol=1e-6)
    np.testing.assert_allclose(seen[2], [0.09, -0.18], atol=1e-6)
    np.testing.assert_allclose(seen[4], [0.1, -0.2], atol=1e-6)
    ctrl.reset()
    np.testing.assert_allclose(ctrl.observe(_state(), _ref((0.1, 0.0, -0.2)))[[6, 8]], [0.03, -0.06],
                               atol=1e-6)


def test_action_mapping_positions_wheel_velocities_and_gains():
    raw = np.array([0.4, -0.4, 0.8, -0.8, 0.5, -0.25, 0.6], np.float32)
    ctrl = _ctrl(forward_fn=lambda obs: raw)
    pos = list(OBS_DEFAULT)
    pos[5], pos[6] = 12.0, -3.0                                # wheels anywhere
    t = ctrl.step(_state(pos), _ref())
    np.testing.assert_allclose(t.position, [0.4, 0.2, 0.7, 0.3, 12.0, -3.0, 0.3], atol=1e-6)
    np.testing.assert_allclose(t.velocity, [0, 0, 0, 0, 10.0, -5.0, 0], atol=1e-6)
    np.testing.assert_allclose(t.kp, KP)
    np.testing.assert_allclose(t.kd, KD)
    np.testing.assert_allclose(ctrl._last_action, raw)        # raw output fed back


def test_missing_head_gyro_is_refused():
    st = _state()
    st.extra.clear()
    with pytest.raises(ValueError, match="head gyro"):
        _ctrl().observe(st, _ref())


def test_wheels_must_be_velocity_driven():
    with pytest.raises(ValueError, match="wheels"):
        BeniLocoController(default_pos=DEFAULT_POS, forward_fn=lambda o: np.zeros(7),
                           joint_names=JOINT_NAMES, obs_joint_names=OBS_JOINT_NAMES,
                           kp=[0.5, 0.5, 0.5, 0.5, 1.0, 0.0, 3.0], **_PROFILE_KW)


@pytest.mark.skipif(not (POLICIES / "policy.onnx").is_file(), reason="no Open-Beni policy.onnx")
def test_policy_onnx_contract_and_recurrent_state():
    pytest.importorskip("onnxruntime")
    fn = load_onnx_runner(str(POLICIES / "policy.onnx"), state={"h_in": "h_out"})
    assert fn.stateful
    obs = _ctrl().observe(_state(), _ref())
    a1, a2 = fn(obs), fn(obs)
    assert a1.shape == (7,) and np.all(np.isfinite(a1))
    assert not np.allclose(a1, a2)            # the hidden state moved
    fn.reset()
    np.testing.assert_allclose(fn(obs), a1, atol=1e-6)


@pytest.mark.skipif(not (POLICIES / "policy.onnx").is_file(), reason="no Open-Beni policy.onnx")
def test_profile_builds_from_checkpoint_dir():
    pytest.importorskip("onnxruntime")
    import hiwbc

    ctrl = hiwbc.load("beni_loco/mondo_beni", checkpoint_dir=str(POLICIES))
    assert ctrl.joint_names == JOINT_NAMES
    t = ctrl.step(_state(), _ref())
    assert t.velocity is not None and t.position.shape == (7,)


def _hirobot_beni_sim():
    """hiRobot's mondo_beni_mujoco with its model fetched, or a skip reason."""
    try:
        import mujoco  # noqa: F401
        from hirobot import Action
        from hirobot.loading.config import available_configs, load_config
    except ImportError as e:
        return f"no hirobot / mujoco ({e.name})"
    if "joint_velocity" not in Action.model_fields:
        return "this hirobot has no Action.joint_velocity"
    if "robots/mondo_beni_mujoco" not in available_configs("robots"):
        return "this hirobot has no mondo_beni_mujoco"
    mjcf = Path(load_config("body/mondo/beni")["model"]["mjcf"])
    if not mjcf.expanduser().is_file():
        return f"no Beni model ({mjcf}; hirobot assets fetch mondo_beni)"
    return None


@pytest.mark.skipif(not (POLICIES / "policy.onnx").is_file(), reason="no Open-Beni policy.onnx")
def test_balances_and_drives_on_hirobot_mondo_beni_mujoco():
    """Closed loop through WbcRobot on hiRobot's simulated Beni: stand 2 s, then vx 0.5 for 2 s."""
    skip = _hirobot_beni_sim()
    if skip:
        pytest.skip(skip)
    from hirobot import Action, ControlMode, make_robot

    from hiwbc.robot import WbcRobot

    robot = WbcRobot(make_robot("mondo_beni_mujoco", sim={"realtime": False}), "beni_loco/mondo_beni",
                     checkpoint_dir=str(POLICIES), start_seconds=0.0, direct_kp=[2.0], direct_kd=[0.0])
    robot.connect()
    try:
        x0 = robot.get_observation().base_position[0]
        tilt, zmin = 0.0, 1.0
        for vx in (0.0, 0.5):
            for _ in range(round(2.0 / robot.dt)):
                robot.send_action(Action(mode=ControlMode.BASE_VELOCITY,
                                         base_velocity=np.array([vx, 0.0, 0.0])))
                o = robot.get_observation()
                x, y = o.base_orientation[:2]
                tilt = max(tilt, float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))))
                zmin = min(zmin, float(o.base_position[2]))
        assert robot.fault is None
        assert zmin > 0.09, zmin                  # standing ~0.11 m
        assert tilt < 10.0, tilt
        assert o.base_position[0] - x0 > 0.4      # ramped to 0.5 m/s over 2 s: ~0.6 m in sim
    finally:
        robot.disconnect()
