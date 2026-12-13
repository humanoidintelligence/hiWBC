"""``manager_policy``: observation laid out from mjlab export metadata.

Built from hand-written metadata dicts (the strings mjlab's exporter writes), no ONNX
file. Pins the term order, the per-term processing (clip -> scale -> history) and the
history layout by value, and checks each load-time rejection.
"""

import subprocess
import sys

import numpy as np
import pytest

import hiwbc
from hiwbc import ControllerState, Reference, ReferenceKind
from hiwbc.controllers.manager_policy import (
    REQUIRED_KEYS,
    ManagerPolicyController,
    MetadataError,
    parse_metadata,
    register_obs_term,
)

J = ("left_knee_joint", "right_knee_joint")   # mjlab spelling; hiWBC drops "_joint"


def _meta(terms=("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions",
                 "command"), *, history=None, scale=None, clip=None, **over):
    """Metadata as mjlab writes it: comma lists, 3 decimals, ';' inside an entry."""
    n = len(terms)
    m = {
        "run_path": "test",
        "joint_names": ",".join(J),
        "joint_stiffness": "40.179,99.098",
        "joint_damping": "2.558,6.309",
        "default_joint_pos": "0.669,0.669",
        "action_scale": "0.351,0.351",
        "command_names": "twist",
        "observation_names": ",".join(terms),
        "observation_terms_scale": ",".join(scale or ["1.000"] * n),
        "observation_terms_clip": ",".join(clip or ["-inf;inf"] * n),
        "observation_terms_history_length": ",".join(history or ["0.000"] * n),
        "observation_terms_flatten_history_dim": ",".join(["1.000"] * n),
    }
    m.update(over)
    return m


def _state(tick=0, lin=None):
    """Every field encodes the tick, so a history frame is identifiable by value."""
    v = float(tick + 1)
    return ControllerState(
        dof_pos=np.array([0.669 + v, 0.669 + 10 * v], np.float32),
        dof_vel=np.array([v, -v], np.float32),
        base_quat=np.array([0, 0, 0, 1], np.float32),
        base_ang_vel=np.array([v, 2 * v, 3 * v], np.float32),
        base_lin_vel=lin,
    )


def _ref(cmd=(0.5, -0.2, 0.3)):
    return Reference(ReferenceKind.VELOCITY, value=np.array(cmd, np.float32))


def _ctrl(meta, obs_dim, fn=None, **kw):
    fn = fn or (lambda obs: np.zeros(2, np.float32))
    return ManagerPolicyController(metadata=meta, obs_dim=obs_dim, forward_fn=fn, **kw)


def _observe(ctrl, ticks):
    """Step ``ticks`` times; return each tick's observation."""
    out, orig = [], ctrl.observe

    def spy(s, r):
        out.append(orig(s, r))
        return out[-1]

    ctrl.observe = spy
    for t in range(ticks):
        ctrl.step(_state(t), _ref())
    return out


# ----- metadata parsing ------------------------------------------------------------
def test_parse_metadata_reads_mjlab_strings():
    spec = parse_metadata(_meta(history=["0.000", "3.000", "0.000", "0.000", "0.000", "0.000"],
                                clip=["-inf;inf", "-1.000;1.000", "-inf;inf", "-inf;inf",
                                      "-inf;inf", "-inf;inf"],
                                scale=["0.250", "1.000;2.000;3.000", "1.000", "0.050",
                                       "1.000", "1.000"]))
    assert spec.joint_names == ("left_knee", "right_knee")
    np.testing.assert_allclose(spec.kp, [40.179, 99.098])
    assert [t.name for t in spec.terms][:2] == ["base_ang_vel", "projected_gravity"]
    g = spec.terms[1]
    assert g.history_length == 3 and g.flatten_history and g.clip == (-1.0, 1.0)
    np.testing.assert_allclose(g.scale, [1, 2, 3])
    assert spec.terms[0].clip == (-np.inf, np.inf) and spec.terms[0].scale.shape == ()
    assert spec.command_names == ("twist",)


def test_scalar_action_scale_is_accepted():
    ctrl = _ctrl(_meta(action_scale="0.250"), 3 + 3 + 2 * 3 + 3)
    assert ctrl.action_scale.shape == ()


# ----- observation layout, by value ---------------------------------------------------
def test_velocity_task_layout_and_values():
    """The mjlab G1 velocity actor terms, in metadata order, with the IMU offset."""
    terms = ("base_lin_vel", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel",
             "actions", "command")
    ctrl = _ctrl(_meta(terms), 3 * 3 + 2 * 3 + 3, imu_offset=(0.1, 0.0, -0.1))
    assert ctrl.observation_layout == [("base_lin_vel", 3, 1), ("base_ang_vel", 3, 1),
                                       ("projected_gravity", 3, 1), ("joint_pos", 2, 1),
                                       ("joint_vel", 2, 1), ("actions", 2, 1), ("command", 3, 1)]
    lin = np.array([0.5, 0.0, 0.0], np.float32)
    s = _state(0, lin=lin)
    obs = ctrl.observe(s, _ref())
    w, r = s.base_ang_vel, np.array([0.1, 0.0, -0.1])
    np.testing.assert_allclose(obs[0:3], lin + np.cross(w, r), atol=1e-6)   # v at the IMU
    np.testing.assert_allclose(obs[3:6], w)
    np.testing.assert_allclose(obs[6:9], [0, 0, -1])
    np.testing.assert_allclose(obs[9:11], [1, 10], atol=1e-6)                # q - default
    np.testing.assert_allclose(obs[11:13], [1, -1])
    np.testing.assert_allclose(obs[13:15], [0, 0])                           # no action yet
    np.testing.assert_allclose(obs[15:18], [0.5, -0.2, 0.3])


def test_actions_term_is_previous_raw_action_and_target_is_default_plus_scale():
    raw = np.array([1.0, -2.0], np.float32)
    ctrl = _ctrl(_meta(("actions",)), 2, fn=lambda obs: raw)
    out = ctrl.step(_state(), _ref())
    np.testing.assert_allclose(out.position, [0.669 + 0.351, 0.669 - 0.702], atol=1e-6)
    np.testing.assert_allclose(out.kp, [40.179, 99.098], atol=1e-4)
    obs = _observe(ctrl, 1)[0]
    np.testing.assert_allclose(obs, raw)      # raw, before scale / offset
    ctrl.reset()
    np.testing.assert_allclose(_observe(ctrl, 1)[0], [0, 0])


def test_history_is_per_term_oldest_first_and_starts_filled_with_the_first_frame():
    """H = 3 on two terms: [A_t-2, A_t-1, A_t, B_t-2, B_t-1, B_t]; a fresh buffer repeats frame 0."""
    meta = _meta(("base_ang_vel", "joint_vel"), history=["3.000", "3.000"])
    ctrl = _ctrl(meta, 3 * 3 + 2 * 3)
    assert ctrl.observation_layout == [("base_ang_vel", 3, 3), ("joint_vel", 2, 3)]
    obs = _observe(ctrl, 4)
    w = lambda t: [t + 1, 2 * (t + 1), 3 * (t + 1)]
    dq = lambda t: [t + 1, -(t + 1)]
    np.testing.assert_allclose(obs[0], w(0) * 3 + dq(0) * 3)
    np.testing.assert_allclose(obs[1], w(0) + w(0) + w(1) + dq(0) + dq(0) + dq(1))
    np.testing.assert_allclose(obs[3], w(1) + w(2) + w(3) + dq(1) + dq(2) + dq(3))
    ctrl.reset()   # reset empties the history: the next tick fills it again
    np.testing.assert_allclose(_observe(ctrl, 1)[0], w(0) * 3 + dq(0) * 3)


def test_mixed_history_lengths_keep_metadata_order():
    meta = _meta(("joint_vel", "base_ang_vel"), history=["2.000", "0.000"])
    obs = _observe(_ctrl(meta, 2 * 2 + 3), 2)
    np.testing.assert_allclose(obs[1], [1, -1, 2, -2, 2, 4, 6])


def test_clip_then_scale_then_history():
    meta = _meta(("base_ang_vel",), history=["2.000"], clip=["-2.500;2.500"], scale=["0.500"])
    obs = _observe(_ctrl(meta, 6), 2)
    # tick 1: w = (2, 4, 6) -> clip (2, 2.5, 2.5) -> x0.5; tick 0 (1, 2, 3) -> (1, 2, 2.5) x0.5
    np.testing.assert_allclose(obs[1], [0.5, 1.0, 1.25, 1.0, 1.25, 1.25])


def test_command_term_depends_on_command_names():
    meta = _meta(("command",), command_names="motion")
    with pytest.raises(MetadataError, match=r"\['command'\] have no registered"):
        _ctrl(meta, 3)


def test_registered_term_for_a_command_takes_precedence(monkeypatch):
    from hiwbc.controllers.manager_policy import controller_manager_policy as manager

    monkeypatch.setattr(manager, "_OBS_TERMS", dict(manager._OBS_TERMS))

    @register_obs_term("command", dim=1, command="test_scalar_cmd")
    def _cmd(ctrl, state, reference):
        return np.array([42.0])

    obs = _observe(_ctrl(_meta(("command",), command_names="test_scalar_cmd"), 1), 1)
    np.testing.assert_allclose(obs[0], [42.0])
    with pytest.raises(ValueError, match="already registered"):
        register_obs_term("command", dim=1, command="test_scalar_cmd")(_cmd)


# ----- load-time rejections -------------------------------------------------------------
@pytest.mark.parametrize("key", REQUIRED_KEYS)
def test_missing_required_key_is_rejected(key):
    meta = _meta()
    del meta[key]
    with pytest.raises(MetadataError, match="missing required key"):
        _ctrl(meta, 15)


def test_unregistered_term_is_rejected():
    with pytest.raises(MetadataError, match=r"\['height_scan'\] have no registered"):
        _ctrl(_meta(("base_ang_vel", "height_scan")), 3 + 187)


def test_obs_size_mismatch_is_rejected():
    with pytest.raises(MetadataError, match="add up to 15 values.*takes 16"):
        _ctrl(_meta(), 16)
    with pytest.raises(MetadataError, match="add up to 9"):   # history counted in the size
        _ctrl(_meta(("base_ang_vel",), history=["3.000"]), 3)


def test_term_scale_of_the_wrong_size_is_rejected():
    with pytest.raises(MetadataError, match="scale has 2 values for 3"):
        _ctrl(_meta(("base_ang_vel",), scale=["1.000;2.000"]), 3)


def test_joint_not_on_the_robot_is_rejected():
    with pytest.raises(MetadataError, match=r"\['right_knee'\] are not on the robot"):
        _ctrl(_meta(), 15, robot_joint_names=["left_knee", "left_hip_pitch"])


@pytest.mark.parametrize("over, match", [
    ({"joint_stiffness": "40.0"}, "joint_stiffness.*1 values for 2 joints"),
    ({"action_scale": "0.1,0.2,0.3"}, "action_scale.*3 values"),
    ({"joint_names": "a_joint,a_joint"}, "repeats a joint"),
    ({"observation_terms_clip": "-inf;inf"}, "1 entries for 6 terms"),
    ({"observation_terms_clip": ",".join(["1.000;-1.000"] * 6)}, "not a \\[min, max\\]"),
    ({"observation_terms_history_length": ",".join(["1.500"] * 6)}, "whole number"),
    ({"observation_terms_scale": ",".join(["abc"] * 6)}, "not a number"),
])
def test_malformed_metadata_is_rejected(over, match):
    with pytest.raises(MetadataError, match=match):
        _ctrl(_meta(**over), 15)


def test_unflattened_history_is_rejected():
    meta = _meta(("base_ang_vel",), history=["2.000"],
                 observation_terms_flatten_history_dim="0.000")
    with pytest.raises(MetadataError, match="unflattened history"):
        _ctrl(meta, 6)


def test_base_lin_vel_without_a_velocity_in_the_state_fails_the_step():
    ctrl = _ctrl(_meta(("base_lin_vel",)), 3)
    with pytest.raises(ValueError, match="base_lin_vel"):
        ctrl.step(_state(), _ref())


def test_joint_table_override_must_agree_with_metadata_rounding():
    full = [0.66900003, 0.669]
    ctrl = _ctrl(_meta(), 15, joint_table={"default_pos": full, "action_scale": [0.3506614] * 2})
    np.testing.assert_allclose(ctrl.action_scale, [0.3506614] * 2)
    with pytest.raises(ValueError, match="disagrees"):
        _ctrl(_meta(), 15, joint_table={"action_scale": [0.4, 0.4]})


# ----- profile and registry ----------------------------------------------------------------
def test_controller_and_profile_are_registered_without_a_model_runtime():
    assert "manager_policy" in hiwbc.available_controllers()
    assert "manager_policy/unitree_g1" in hiwbc.available_profiles()
    code = ("import sys, hiwbc, hiwbc.controllers.manager_policy, hiwbc.configs.manager_policy.unitree_g1; "
            "print('onnxruntime' in sys.modules, 'torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]


def test_g1_profile_full_precision_table_rounds_to_mjlab_metadata():
    """The profile's mjlab G1 constants match what the exporter writes, to its 3 decimals."""
    from hiwbc.configs.manager_policy.unitree_g1 import G1_MJLAB_TABLE

    exported_scale = [0.548, 0.351, 0.548, 0.351, 0.439, 0.439] * 2 + [0.548, 0.439, 0.439] + \
        [0.439] * 5 + [0.075, 0.075] + [0.439] * 5 + [0.075, 0.075]
    exported_default = [-0.312, 0, 0, 0.669, -0.363, 0] * 2 + [0, 0, 0] + \
        [0.2, 0.2, 0, 0.6, 0, 0, 0] + [0.2, -0.2, 0, 0.6, 0, 0, 0]
    np.testing.assert_allclose(G1_MJLAB_TABLE["action_scale"], exported_scale, atol=5e-4)
    np.testing.assert_allclose(G1_MJLAB_TABLE["default_pos"], exported_default, atol=1e-9)


def test_g1_profile_without_a_checkpoint_says_how_to_get_one(tmp_path):
    info = hiwbc.profile_info("manager_policy/unitree_g1", {"path": str(tmp_path / "x.onnx")})
    assert info["missing_files"] == [str(tmp_path / "x.onnx")]
    with pytest.raises(FileNotFoundError):
        hiwbc.load("manager_policy/unitree_g1", path=str(tmp_path / "x.onnx"))
