"""RoboParty observation layout and joint mapping, pinned to Roboparty/roboparty_inference.

Fields from ``src/obs_manager.cpp`` (``get_*_obs``), stacking from ``src/inference_node.cpp``
(``update_obs_history`` / ``update_stacked_obs``), and the per-robot values from
``robots/<robot>/configs/*.yaml`` at commit ``49c7872``. Distinct per-slot values, so a
block that moves fails on the index that moved. No checkpoint needed; the ONNX tests run
when the files are in the profile's model directory (``HIWBC_ROBOPARTY_MODELS``, default
``~/.cache/hiwbc/roboparty``).
"""

from pathlib import Path

import numpy as np
import pytest

from hiwbc import ControllerState, Reference, ReferenceKind, available_controllers, make_controller
from hiwbc.configs.roboparty_loco import _common, rp1, rpo
from hiwbc.controllers.roboparty_loco import RobopartyLocoController
from hiwbc.runtime import load_onnx_runner

MODELS = Path(_common.ROBOPARTY_MODELS).expanduser()
N = 4


def _ctrl(n=N, frame_stack=1, stack_order="frame_major", **kw) -> RobopartyLocoController:
    return RobopartyLocoController(num_actions=n, default_pos=np.zeros(n), forward_fn=lambda o: np.zeros(n),
                                   frame_stack=frame_stack, stack_order=stack_order, **kw)


def _state(tick=0, n=N, quat=(0.0, 0.0, 0.0, 1.0)) -> ControllerState:
    """Each field carries the tick and its own offset, so frames and fields are identifiable."""
    t = float(tick)
    return ControllerState(
        dof_pos=np.full(n, 100.0 + t, dtype=np.float32),
        dof_vel=np.full(n, 200.0 + t, dtype=np.float32),
        base_quat=np.asarray(quat, dtype=np.float32),
        base_ang_vel=np.full(3, 10.0 + t, dtype=np.float32))


def _ref(twist=(0.0, 0.0, 0.0)) -> Reference:
    return Reference(ReferenceKind.VELOCITY, value=np.asarray(twist, dtype=np.float32))


def test_registered():
    assert "roboparty_loco" in available_controllers()
    ctrl = make_controller("roboparty_loco", num_actions=N, default_pos=np.zeros(N),
                           forward_fn=lambda o: np.zeros(N), frame_stack=3, stack_order="term_major")
    assert ctrl.control_dt == pytest.approx(0.02)        # dt 0.004 x decimation 5 (RPO, RP1)
    assert ctrl.obs_len == 3 * (9 + 3 * N)


def test_tick_field_order():
    ctrl = _ctrl()
    ctrl.default_pos = np.array([1.0, 2.0, 3.0, 4.0], np.float32)
    ctrl._last_action = np.array([-1.0, -2.0, -3.0, -4.0], np.float32)
    obs = ctrl.observe(_state(), _ref((0.3, -0.2, 0.5)))
    want = [10.0] * 3                                    # ang_vel
    want += [0.0, 0.0, -1.0]                             # gravity_b, upright
    want += [0.3, -0.2, 0.5]                             # cmd_vel
    want += [99.0, 98.0, 97.0, 96.0]                     # dof_pos - default
    want += [200.0] * N                                  # dof_vel
    want += [-1.0, -2.0, -3.0, -4.0]                     # last_action (raw)
    np.testing.assert_allclose(obs, want, atol=1e-6)


def test_frame_major_is_whole_ticks_oldest_first():
    ctrl = _ctrl(frame_stack=3, stack_order="frame_major")
    for t in range(4):
        obs = ctrl.observe(_state(t), _ref())
    ticks = obs.reshape(3, -1)
    np.testing.assert_allclose(ticks[:, 0], [11.0, 12.0, 13.0])     # ang_vel of ticks 1, 2, 3
    np.testing.assert_allclose(ticks[:, 9], [101.0, 102.0, 103.0])  # dof_pos of ticks 1, 2, 3


def test_term_major_groups_each_field_oldest_first():
    ctrl = _ctrl(frame_stack=3, stack_order="term_major")
    for t in range(4):
        obs = ctrl.observe(_state(t), _ref())
    # ang_vel x3 frames, gravity x3, cmd x3, dof_pos x3, dof_vel x3, last_action x3
    np.testing.assert_allclose(obs[0:9], np.repeat([11.0, 12.0, 13.0], 3))
    np.testing.assert_allclose(obs[9:18], [0.0, 0.0, -1.0] * 3)
    start = 27
    np.testing.assert_allclose(obs[start:start + 3 * N], np.repeat([101.0, 102.0, 103.0], N))
    start += 3 * N
    np.testing.assert_allclose(obs[start:start + 3 * N], np.repeat([201.0, 202.0, 203.0], N))
    assert obs.shape == (3 * (9 + 3 * N),)


@pytest.mark.parametrize("order", ["frame_major", "term_major"])
def test_first_tick_fills_every_frame_and_reset_clears(order):
    ctrl = _ctrl(frame_stack=3, stack_order=order)
    first = ctrl.observe(_state(5), _ref())
    again = _ctrl(frame_stack=1).observe(_state(5), _ref())
    np.testing.assert_allclose(np.sort(first), np.sort(np.tile(again, 3)))
    ctrl.observe(_state(6), _ref())
    ctrl.reset()
    np.testing.assert_allclose(ctrl.observe(_state(5), _ref()), first)


def test_command_is_clipped_like_clip_cmd():
    ctrl = _ctrl(command_clip=((-0.4, 0.6), (-0.4, 0.4), (-0.8, 0.8)))
    obs = ctrl.observe(_state(), _ref((1.0, -1.0, 2.0)))
    np.testing.assert_allclose(obs[6:9], [0.6, -0.4, 0.8])


def test_action_is_default_plus_quarter_raw():
    raw = np.array([1.0, -1.0, 2.0, 0.0], np.float32)
    ctrl = RobopartyLocoController(num_actions=N, default_pos=[0.1, 0.2, 0.3, 0.4], forward_fn=lambda o: raw,
                                   frame_stack=1, stack_order="frame_major")
    target = ctrl.step(_state(), _ref())
    np.testing.assert_allclose(target.position, [0.35, -0.05, 0.8, 0.4], atol=1e-6)
    np.testing.assert_allclose(ctrl._last_action, raw)  # last_action is the raw output


def test_bad_args_rejected():
    with pytest.raises(ValueError, match="stack_order"):
        _ctrl(stack_order="newest_first")
    with pytest.raises(ValueError, match="frame_stack"):
        _ctrl(frame_stack=0)
    with pytest.raises(ValueError, match="command_clip"):
        _ctrl(command_clip=((1.0, -1.0), (0, 0), (0, 0)))


# ---- profile values, pinned to the deploy configs ------------------------------------

def test_rpo_policy_order_follows_usd2urdf():
    # configs/default.yaml usd2urdf: policy index i drives URDF joint usd2urdf[i].
    v = rpo.DEFAULT
    assert v.joint_names[:5] == ("left_thigh_yaw", "right_thigh_yaw", "torso",
                                 "left_thigh_roll", "right_thigh_roll")
    assert v.joint_names[-2:] == ("left_elbow_yaw", "right_elbow_yaw")
    urdf = ("left_thigh_yaw", "left_thigh_roll", "left_thigh_pitch", "left_knee", "left_ankle_pitch",
            "left_ankle_roll", "right_thigh_yaw", "right_thigh_roll", "right_thigh_pitch", "right_knee",
            "right_ankle_pitch", "right_ankle_roll", "torso", "left_arm_pitch", "left_arm_roll",
            "left_arm_yaw", "left_elbow_pitch", "left_elbow_yaw", "right_arm_pitch", "right_arm_roll",
            "right_arm_yaw", "right_elbow_pitch", "right_elbow_yaw")   # rpo.urdf joint order
    assert tuple(urdf[j] for j in rpo.USD2URDF) == v.joint_names
    pos = dict(zip(v.joint_names, v.default_pos, strict=True))
    kp = dict(zip(v.joint_names, v.kp, strict=True))
    assert pos["left_knee"] == 0.3 and pos["right_arm_roll"] == -0.06 and pos["left_elbow_pitch"] == 0.78
    assert kp["torso"] == 150.0 and kp["left_elbow_yaw"] == 20.0 and kp["right_knee"] == 150.0


def test_rp1_values():
    v = rp1.DEFAULT
    assert len(v.joint_names) == 28 and v.joint_names[12:14] == ("waist_roll", "waist_yaw")
    pos = dict(zip(v.joint_names, v.default_pos, strict=True))
    assert pos["left_knee"] == -0.3 and pos["right_knee"] == 0.3 and pos["right_elbow"] == 1.2
    assert v.frame_stack == 3 and v.stack_order == "term_major"


@pytest.mark.parametrize("variant, obs, act", [
    (rpo.DEFAULT, 780, 23), (rpo.AMP, 234, 23),
    (rp1.DEFAULT, 279, 28), (rp1.ROUGH, 279, 28)])
def test_layout_size_matches_the_onnx(variant, obs, act):
    ctrl = RobopartyLocoController(num_actions=act, default_pos=variant.default_pos,
                                   forward_fn=lambda o: np.zeros(act), frame_stack=variant.frame_stack,
                                   stack_order=variant.stack_order)
    assert ctrl.obs_len == obs
    path = MODELS / variant.checkpoint
    if not path.is_file():
        pytest.skip(f"{path} not present")
    pytest.importorskip("onnxruntime")
    fn = load_onnx_runner(str(path), num_threads=1)
    out = fn(np.zeros(obs, np.float32))
    assert out.shape == (act,) and np.all(np.isfinite(out))
