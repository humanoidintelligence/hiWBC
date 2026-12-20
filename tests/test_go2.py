"""Go2 ``unitree_loco/unitree_go2``: robogauge's observation layout, joint order and history fill.

Pinned to robogauge/code ``f116b00`` ``unitree_cpp_deploy``: ``params/deploy.yaml``
(scales, default pose, joint_ids_map) and ``ObservationTermCfg`` (term-major, oldest
first, reset fills every frame with the first observation). No checkpoint needed; the
ONNX and closed-loop tests run when the weights are in ``HIWBC_GO2_MODELS`` (default
``~/.cache/hiwbc/go2``) and, for the loop, hiRobot has ``unitree_go2_mujoco``.
"""

from pathlib import Path

import numpy as np
import pytest

from hiwbc import ControllerState, Reference, ReferenceKind
from hiwbc.configs.unitree_loco.unitree_go2 import (
    BEST,
    DEFAULT_POS,
    FAST,
    GO2_MODELS,
    JOINT_NAMES,
    PARAMS,
)
from hiwbc.controllers.unitree_loco import UnitreeLocoController

MODELS = Path(GO2_MODELS).expanduser()
HAVE_WEIGHTS = all((MODELS / v.checkpoint).is_file() for v in (BEST, FAST))

#: hiRobot / SDK order (FR, FL, RR, RL) and robogauge's joint_ids_map (policy -> SDK index).
SDK = tuple(f"{leg}_{j}_joint" for leg in ("FR", "FL", "RR", "RL") for j in ("hip", "thigh", "calf"))
JOINT_IDS_MAP = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)


def test_joint_order_is_robogauge_joint_ids_map():
    assert tuple(SDK[i] for i in JOINT_IDS_MAP) == JOINT_NAMES
    # unitree_rl_gym's Go2 pose: hips +0.1 left / -0.1 right, thighs 0.8 front / 1.0 rear.
    pose = dict(zip(JOINT_NAMES, DEFAULT_POS, strict=True))
    assert pose["FL_hip_joint"] == 0.1 and pose["FR_hip_joint"] == -0.1
    assert pose["RL_thigh_joint"] == 1.0 and pose["FR_calf_joint"] == -1.5


def _ctrl(fn=None):
    return UnitreeLocoController(num_actions=12, default_pos=DEFAULT_POS, joint_names=JOINT_NAMES,
                                 forward_fn=fn or (lambda o: np.zeros(12)), kp=(20.0,) * 12, kd=(0.5,) * 12,
                                 **PARAMS)


def _state(k=0.0):
    return ControllerState(
        dof_pos=np.asarray(DEFAULT_POS, np.float32) + 0.01 * (np.arange(12) + 1) + k,
        dof_vel=np.arange(12, dtype=np.float32) + 100 * k,
        base_quat=np.array([0.0, 0.0, 0.0, 1.0], np.float32),
        base_ang_vel=np.array([1.0, 2.0, 3.0], np.float32) + k,
    )


def _ref(v=(0.5, -0.25, 1.0)):
    return Reference(kind=ReferenceKind.VELOCITY, value=np.asarray(v, np.float32))


def _terms(obs):
    sizes = (3, 3, 3, 12, 12, 12)
    out, i = [], 0
    for n in sizes:
        out.append(obs[i:i + 5 * n].reshape(5, n))
        i += 5 * n
    assert i == obs.size == 225
    return out


def test_observation_layout_and_scales():
    ang, grav, cmd, q, dq, act = _terms(_ctrl().observe(_state(), _ref()))
    np.testing.assert_allclose(ang[-1], [0.25, 0.5, 0.75])               # x 0.25
    np.testing.assert_allclose(grav[-1], [0, 0, -1], atol=1e-6)
    np.testing.assert_allclose(cmd[-1], [1.0, -0.5, 0.25])               # m/s x (2, 2, 0.25)
    np.testing.assert_allclose(q[-1], 0.01 * (np.arange(12) + 1), atol=1e-6)
    np.testing.assert_allclose(dq[-1], 0.05 * np.arange(12), atol=1e-6)
    np.testing.assert_allclose(act[-1], 0.0)


def test_history_starts_full_of_the_first_frame_then_shifts_oldest_first():
    c = _ctrl()
    first = _terms(c.observe(_state(0.0), _ref()))
    for t in first:
        assert np.allclose(t, t[0])                                       # not zeros
    second = _terms(c.observe(_state(1.0), _ref()))
    for a, b in zip(first, second, strict=True):
        np.testing.assert_allclose(b[:4], a[:4])                          # 4 copies of frame 1
    np.testing.assert_allclose(second[0][-1], [0.5, 0.75, 1.0])           # newest last
    c.reset()
    again = _terms(c.observe(_state(1.0), _ref()))
    assert np.allclose(again[0], again[0][-1])                            # reset refills


def test_zero_fill_default_unchanged():
    c = UnitreeLocoController(num_actions=12, default_pos=DEFAULT_POS, forward_fn=lambda o: np.zeros(12),
                              with_gait=False, history_length=5)
    ang = _terms(c.observe(_state(), _ref()))[0]
    np.testing.assert_allclose(ang[:4], 0.0)
    with pytest.raises(ValueError, match="history_fill"):
        UnitreeLocoController(num_actions=12, default_pos=DEFAULT_POS, forward_fn=lambda o: np.zeros(12),
                              with_gait=False, history_length=5, history_fill="last")


def test_action_is_quarter_scaled_residual_and_fed_back():
    c = _ctrl(lambda o: np.full(12, 0.4, np.float32))
    t = c.step(_state(), _ref())
    np.testing.assert_allclose(t.position, np.asarray(DEFAULT_POS) + 0.1, atol=1e-6)
    np.testing.assert_allclose(t.kp, 20.0)
    np.testing.assert_allclose(t.kd, 0.5)
    act = _terms(c.observe(_state(), _ref()))[5]
    np.testing.assert_allclose(act[-1], 0.4)                              # unscaled last action


def test_profile_info():
    import hiwbc

    for variant, v in (("default", BEST), ("fast", FAST)):
        info = hiwbc.profile_info("unitree_loco/unitree_go2", {"variant": variant})
        assert tuple(info["joint_names"]) == JOINT_NAMES
        lim = np.asarray(info["velocity_limits"])
        assert lim.shape == (3, 2) and np.all(lim[:, 0] <= 0) and np.all(lim[:, 1] > 0)
        # inside hiRobot's unitree_go2_mujoco safety.max_base_velocity [3.0, 1.0, 2.0]
        assert np.all(np.abs(lim) <= np.array([[3.0], [1.0], [2.0]]))
        assert info["description"] and info["variant"] == variant
    assert hiwbc.profile_info("unitree_loco/unitree_go2")["locomotion"]["turn_in_place"] is True


def test_setup_source_pins_both_runs():
    from hiwbc.configs._sources import SOURCES

    src = SOURCES["unitree_loco/unitree_go2"]
    assert set(src) == {BEST.checkpoint, FAST.checkpoint}
    for s in src.values():
        assert "f116b00a934262348f41cbfd0d07cc4cb6fbf8d8" in s.url and s.license == "MIT"
        assert len(s.sha256) == 64 and s.size > 1_000_000


def test_robot_config_is_shipped():
    import yaml

    import hiwbc

    path = hiwbc.robot_configs()["unitree_go2_loco"]
    cfg = yaml.safe_load(Path(path).read_text())
    assert cfg["defaults"] == ["robots/unitree_go2_mujoco"]
    assert cfg["layers"][0]["type"] == "wbc"
    assert cfg["layers"][0]["profile"] == "unitree_loco/unitree_go2"


@pytest.mark.skipif(not HAVE_WEIGHTS, reason="no robogauge Go2 policy.onnx")
@pytest.mark.parametrize("variant", ["default", "fast"])
def test_onnx_contract(variant):
    pytest.importorskip("onnxruntime")
    import hiwbc

    ctrl = hiwbc.load("unitree_loco/unitree_go2", variant=variant)
    t = ctrl.step(_state(), _ref())
    assert t.position.shape == (12,) and np.all(np.isfinite(t.position))


def _hirobot_go2_sim():
    """hiRobot's unitree_go2_mujoco with its model fetched, or a skip reason."""
    try:
        import mujoco  # noqa: F401
        from hirobot.loading.config import available_configs, load_config
    except ImportError as e:
        return f"no hirobot / mujoco ({e.name})"
    if "robots/unitree_go2_mujoco" not in available_configs("robots"):
        return "this hirobot has no unitree_go2_mujoco"
    mjcf = Path(load_config("body/unitree/go2")["model"]["mjcf"])
    if not mjcf.expanduser().is_file():
        return f"no Go2 model ({mjcf}; hirobot assets fetch unitree_go2)"
    return None


@pytest.mark.skipif(not HAVE_WEIGHTS, reason="no robogauge Go2 policy.onnx")
def test_walks_on_hirobot_unitree_go2_mujoco():
    """Closed loop through the shipped config: stand 1 s, then vx 0.5 for 3 s."""
    skip = _hirobot_go2_sim()
    if skip:
        pytest.skip(skip)
    pytest.importorskip("onnxruntime")
    from hirobot import Action, ControlMode, make_robot

    import hiwbc

    robot = make_robot(hiwbc.robot_configs()["unitree_go2_loco"])
    robot.connect()
    try:
        x0, zmin = robot.get_observation().base_position[0], 1.0
        for vx, sec in ((0.0, 1.0), (0.5, 3.0)):
            for _ in range(round(sec / robot.dt)):
                robot.send_action(Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.array([vx, 0.0, 0.0])))
                o = robot.get_observation()
                zmin = min(zmin, float(o.base_position[2]))
        assert zmin > 0.2, zmin                   # standing ~0.35 m
        assert o.base_position[0] - x0 > 0.8      # ~0.4 m/s measured
    finally:
        robot.disconnect()
