"""Microduck observation layout, pinned to pollen-robotics/microduck ``duck-control/src/obs.rs``.

The values follow obs.rs's own tests (``imu()``, ``command()``, distinct per-slot values), so
any block that moves fails on the index that moved. No checkpoints needed; the last test runs
Pollen's ONNX when ``velstand.onnx`` is in the profile's model directory (``HIWBC_MICRODUCK_MODELS``,
default ``~/.cache/hiwbc/microduck``).
"""

from pathlib import Path

import numpy as np
import pytest

from hiwbc import ControllerState, Reference, ReferenceKind, available_controllers, make_controller
from hiwbc.configs.microduck_loco.pollen_microduck import MICRODUCK_MODELS
from hiwbc.controllers.microduck_loco import MicroduckLocoController

# duck-control/src/model.rs DEFAULT_POSITION, mouth (index 9) left out.
HOME = [0.0, -0.0873, -0.4579, -0.0049, 0.4530, 0.3491, 0.3491, 0.0, 0.0,
        0.0, 0.0873, 0.4579, 0.0049, -0.4530]
POLICIES = Path(MICRODUCK_MODELS).expanduser()


def _ctrl(forward_fn=lambda obs: np.zeros(14, dtype=np.float32)) -> MicroduckLocoController:
    return MicroduckLocoController(default_pos=HOME, forward_fn=forward_fn)


def _state(pos=None, vel=None, quat=(0.0, 0.0, 0.0, 1.0), gyro=(0.0, 0.0, 0.0)) -> ControllerState:
    return ControllerState(
        dof_pos=np.asarray(HOME if pos is None else pos, dtype=np.float32),
        dof_vel=np.zeros(14, dtype=np.float32) if vel is None else np.asarray(vel, dtype=np.float32),
        base_quat=np.asarray(quat, dtype=np.float32),
        base_ang_vel=np.asarray(gyro, dtype=np.float32),
    )


def _ref(twist=(0.1, 0.2, 0.3), **extra) -> Reference:
    return Reference(ReferenceKind.VELOCITY, value=np.asarray(twist, dtype=np.float32), extra=extra)


def test_registered():
    assert "microduck_loco" in available_controllers()
    ctrl = make_controller("microduck_loco", default_pos=HOME, forward_fn=lambda o: np.zeros(14))
    assert ctrl.num_actions == 14
    assert ctrl.control_dt == pytest.approx(0.02)


def test_every_slot_lands_where_obs_rs_puts_it():
    """obs.rs ``the_mouth_layout_is_the_training_repos_index_for_index``, legacy (61-D) form."""
    ctrl = _ctrl()
    pos = [h + 0.01 * (j + 1) for j, h in enumerate(HOME)]
    vel = [1.0 + j for j in range(14)]
    ctrl._last_action = -(1.0 + np.arange(14, dtype=np.float32))
    obs = ctrl.observe(
        _state(pos, vel, gyro=(1.0, 2.0, 3.0)),
        _ref(head_pose=(0.4, 0.5, 0.6, 0.7), body_pose=(0.8, 0.9, 1.0)))
    want = [1.0, 2.0, 3.0,                          # 0..3 gyro
            0.0, 0.0, -1.0]                         # 3..6 gravity, upright
    want += [0.01 * (j + 1) for j in range(14)]     # 6..20 position - home
    want += [1.0 + j for j in range(14)]            # 20..34 velocity
    want += [-(1.0 + j) for j in range(14)]         # 34..48 previous action
    want += [0.1, 0.2, 0.3]                         # 48..51 twist
    want += [0.4, 0.5, 0.6, 0.7]                    # 51..55 head
    want += [0.0, 0.0, 0.8, 0.9, 1.0, 0.0]          # 55..61 body x y z roll pitch yaw
    assert obs.shape == (61,) and len(want) == 61
    np.testing.assert_allclose(obs, want, atol=1e-6)


def test_absent_head_and_body_commands_are_zero():
    obs = _ctrl().observe(_state(), _ref((0.3, 0.0, -0.5)))
    np.testing.assert_allclose(obs[48:], [0.3, 0.0, -0.5] + [0.0] * 10, atol=1e-7)


def test_gravity_matches_imu_rs():
    """imu.rs: gravity = rotate_inverse(quat, [0, 0, -1]); hiWBC quats are [x, y, z, w]."""
    th = 0.3  # pitch nose-down about +y
    quat = (0.0, np.sin(th / 2), 0.0, np.cos(th / 2))
    obs = _ctrl().observe(_state(quat=quat), _ref())
    np.testing.assert_allclose(obs[3:6], [np.sin(th), 0.0, -np.cos(th)], atol=1e-6)


def test_target_is_home_plus_raw_action_and_feeds_back():
    action = np.linspace(-0.2, 0.2, 14).astype(np.float32)
    ctrl = _ctrl(lambda obs: action)
    out = ctrl.step(_state(), _ref())
    np.testing.assert_allclose(out.position, np.asarray(HOME) + action, atol=1e-6)
    assert out.kp is None and out.kd is None  # gains are the robot's (servo firmware)
    np.testing.assert_allclose(ctrl.observe(_state(), _ref())[34:48], action, atol=1e-7)
    ctrl.reset()
    np.testing.assert_array_equal(ctrl.observe(_state(), _ref())[34:48], 0.0)


@pytest.mark.parametrize("bad", [
    {"value": np.zeros(2)},
    {"value": np.zeros(3), "extra": {"head_pose": np.zeros(3)}},
    {"value": np.zeros(3), "extra": {"body_pose": np.zeros(6)}},
])
def test_wrong_command_widths_are_refused(bad):
    with pytest.raises(ValueError):
        _ctrl().observe(_state(), Reference(ReferenceKind.VELOCITY, **bad))


@pytest.mark.skipif(not (POLICIES / "velstand.onnx").exists(), reason="Pollen's ONNX not downloaded")
def test_velstand_onnx_contract():
    ort = pytest.importorskip("onnxruntime")
    sess = ort.InferenceSession(str(POLICIES / "velstand.onnx"))
    meta = sess.get_modelmeta().custom_metadata_map
    assert [i.shape for i in sess.get_inputs()] == [[1, 61]]
    assert [o.shape for o in sess.get_outputs()] == [[1, 14]]
    np.testing.assert_allclose([float(x) for x in meta["default_joint_pos"].split(",")], HOME, atol=1e-3)
    assert float(meta["action_scale"]) == 1.0
    ctrl = _ctrl(lambda obs: sess.run(None, {"obs": obs[None]})[0][0])
    out = ctrl.step(_state(), _ref((0.0, 0.0, 0.0)))
    assert np.all(np.abs(out.position - np.asarray(HOME)) < 0.5)  # standing at home stays near home


def test_profile_joint_table_and_home():
    from hiwbc.configs.microduck_loco.pollen_microduck import DEFAULT_POS, JOINT_NAMES
    assert len(JOINT_NAMES) == 14 and "mouth" not in JOINT_NAMES
    np.testing.assert_allclose(DEFAULT_POS, HOME)


@pytest.mark.skipif(not (POLICIES / "velstand.onnx").exists(), reason="Pollen's ONNX not downloaded")
def test_profile_builds_from_checkpoint_dir():
    pytest.importorskip("onnxruntime")
    import hiwbc
    ctrl = hiwbc.load("microduck_loco/pollen_microduck", checkpoint_dir=str(POLICIES))
    out = ctrl.step(_state(), _ref((0.0, 0.0, 0.0)))
    assert out.position.shape == (14,)
