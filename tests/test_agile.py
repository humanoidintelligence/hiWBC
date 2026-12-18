"""``agile_loco``: the LEAPP bundle reader, the runner's feedback loop and the controller.

A stub bundle (ONNX + YAML + safetensors written here, the layout of
``nvidia/agile_wbc_unitree_h2``'s ``agile_velocity.*``) pins by value: which state goes
to which input, the joint order, that each ``*_out`` is fed back into its ``*_in``
and that ``reset()`` restores the initial values. The stub's outputs are
``target = joint_pos[driven] + hist``, ``kp = 10 + cmd_x``, ``kd = 1 + quat_w`` and
``hist_out = hist_in + ang_vel_x``. The real-bundle tests run when the three files are in
the profile's directory (``HIWBC_AGILE_MODELS``, default ``~/.cache/hiwbc/agile``).
"""

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from hiwbc import ControllerState, Reference, ReferenceKind, available_controllers
from hiwbc.controllers.agile_loco import (
    AgileLocoController,
    BundleError,
    load_bundle_runner,
    read_bundle,
    read_safetensors,
)

NODE = "Stub-v0"
STATE = ["a_joint", "b_joint", "c_joint", "d_joint"]   # model state order
DRIVEN = ["c_joint", "a_joint"]                         # driven, output order
HIST_INIT = np.array([[0.5, -0.5]], np.float32)


def _write_safetensors(path, tensors):
    header, blob = {}, b""
    for k, v in tensors.items():
        raw = np.asarray(v, "<f4").tobytes()
        header[k] = {"dtype": "F32", "shape": list(np.shape(v)), "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    h = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(h)) + h + blob)


def _onnx(path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    def vi(n, d):
        return helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, d])

    ins = [vi("ang", 3), vi("quat", 4), vi("cmd", 3), vi("jpos", 4), vi("jvel", 4), vi("hist_in", 2)]
    outs = [vi("target", 2), vi("kp", 2), vi("kd", 2), vi("hist_out", 2)]
    const = [helper.make_tensor(n, TensorProto.INT64, [len(v)], v) for n, v in (
        ("_idx", [2, 0]), ("_s0", [0]), ("_s1", [1]), ("_s3", [3]), ("_s4", [4]), ("_ax", [1]))]
    const.append(helper.make_tensor("_ones", TensorProto.FLOAT, [1, 2], [1.0, 1.0]))
    const.append(helper.make_tensor("_ten", TensorProto.FLOAT, [1, 2], [10.0, 10.0]))
    nodes = [
        helper.make_node("Gather", ["jpos", "_idx"], ["sel"], axis=1),
        helper.make_node("Add", ["sel", "hist_in"], ["target"]),
        helper.make_node("Slice", ["cmd", "_s0", "_s1", "_ax"], ["cx"]),
        helper.make_node("Mul", ["cx", "_ones"], ["cx2"]),
        helper.make_node("Add", ["cx2", "_ten"], ["kp"]),
        helper.make_node("Slice", ["quat", "_s3", "_s4", "_ax"], ["qw"]),
        helper.make_node("Mul", ["qw", "_ones"], ["qw2"]),
        helper.make_node("Add", ["qw2", "_ones"], ["kd"]),
        helper.make_node("Slice", ["ang", "_s0", "_s1", "_ax"], ["wx"]),
        helper.make_node("Add", ["hist_in", "wx"], ["hist_out"]),
    ]
    graph = helper.make_graph(nodes, "stub", ins, outs, initializer=const)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def _desc(**changes):
    def tensor(name, n, **kw):
        return {"name": name, "dtype": "float32", "shape": [1, n], "type": "tensor", **kw}

    joints = {"element_names": [list(STATE)]}
    inputs = [
        tensor("ang", 3, kind="state/body/angular_velocity", element_names=[["x", "y", "z"]],
               isaaclab_connection="state:robot:root_ang_vel_b"),
        tensor("quat", 4, kind="state/body/rotation", element_names=[["qx", "qy", "qz", "qw"]],
               isaaclab_connection="state:robot:root_quat_w"),
        tensor("cmd", 3, kind="command/body/velocity",
               element_names=[["lin_vel_x", "lin_vel_y", "ang_vel_z"]],
               isaaclab_connection="command:base_velocity"),
        tensor("jpos", 4, kind="state/joint/position", isaaclab_connection="state:robot:joint_pos", **joints),
        tensor("jvel", 4, kind="state/joint/velocity", isaaclab_connection="state:robot:joint_vel", **joints),
        tensor("hist_in", 2),
    ]
    drv = {"element_names": [list(DRIVEN)]}
    outputs = [tensor("target", 2, kind="target/joint/position", **drv),
               tensor("hist_out", 2),
               tensor("kp", 2, kind="kp", **drv), tensor("kd", 2, kind="kd", **drv)]
    desc = {
        "models": {NODE: {"parameters": {"model_path": "stub.onnx", "backend": "onnx"},
                          "inputs": inputs, "outputs": outputs}},
        "pipeline": {
            "feedback_flow": {f"{NODE}/hist_out": [f"{NODE}/hist_in"]},
            "initial_values": "stub_init.safetensors",
            "inputs": {NODE: ["ang", "quat", "cmd", "jpos", "jvel"]},
            "outputs": {NODE: ["target", "kp", "kd"]},
            "configs": {"frequency": 50.0},
        },
        "agile": {"articulations": {"robot": {
            "joint_names": STATE, "default_joint_pos": [0.1, 0.2, 0.3, 0.4],
            "default_joint_stiffness": [1, 2, 3, 4], "default_joint_damping": [0.1, 0.2, 0.3, 0.4]}}},
    }
    for path, value in changes.items():
        *keys, last = path.split(".")
        node = desc
        for k in keys:
            node = node[int(k)] if isinstance(node, list) else node[k]
        node[last] = value
    return desc


def _bundle(tmp_path, desc=None, init=None):
    import yaml

    _onnx(tmp_path / "stub.onnx")
    _write_safetensors(tmp_path / "stub_init.safetensors",
                       init if init is not None else {f"{NODE}/hist_in": HIST_INIT})
    p = tmp_path / "stub.yaml"
    p.write_text(yaml.safe_dump(desc or _desc()))
    return p


def _controller(tmp_path):
    pytest.importorskip("onnxruntime")
    b = read_bundle(_bundle(tmp_path), frequency=50.0)
    pos, kp, kd = zip(*(b.defaults[j] for j in b.action_joints))
    names = [j.removesuffix("_joint") for j in b.state_joints]
    return AgileLocoController(
        default_pos=pos, kp=kp, kd=kd, joint_names=[j.removesuffix("_joint") for j in b.action_joints],
        obs_joint_names=names, forward_fn=load_bundle_runner(b), control_hz=b.frequency)


def _state(w=0.25, quat_w=0.9):
    return ControllerState(dof_pos=np.array([1.0, 2.0, 3.0, 4.0], np.float32),
                           dof_vel=np.zeros(4, np.float32),
                           base_quat=np.array([0.1, 0.2, 0.3, quat_w], np.float32),
                           base_ang_vel=np.array([w, 7.0, 8.0], np.float32))


def _vel(vx):
    return Reference(ReferenceKind.VELOCITY, value=np.array([vx, 0.0, 0.0]))


def test_registered():
    assert "agile_loco" in available_controllers()


def test_safetensors_roundtrip(tmp_path):
    a = np.arange(6, dtype=np.float32).reshape(2, 1, 3)
    _write_safetensors(tmp_path / "x.safetensors", {"n/a": a, "n/b": np.ones((1, 2))})
    out = read_safetensors(tmp_path / "x.safetensors")
    np.testing.assert_array_equal(out["n/a"], a)
    assert out["n/b"].shape == (1, 2)


def test_read_bundle_orders_by_connection(tmp_path):
    b = read_bundle(_bundle(tmp_path), frequency=50.0)
    assert b.inputs == ("ang", "quat", "cmd", "jpos", "jvel")
    assert b.outputs == ("target", "kp", "kd")
    assert b.feedback == {"hist_in": "hist_out"}
    np.testing.assert_array_equal(b.initial["hist_in"], HIST_INIT)
    assert b.state_joints == tuple(STATE) and b.action_joints == tuple(DRIVEN)
    assert b.defaults["c_joint"] == pytest.approx((0.3, 3.0, 0.3))


def test_inputs_targets_gains_feedback_and_reset_by_value(tmp_path):
    ctrl = _controller(tmp_path)
    assert ctrl.joint_names == ("c", "a") and ctrl.obs_joint_names == ("a", "b", "c", "d")
    np.testing.assert_allclose(ctrl.default_pos, [0.3, 0.1])
    np.testing.assert_allclose(ctrl.kp, [3.0, 1.0])
    ctrl.reset()
    out = ctrl.step(_state(), _vel(0.4))
    # target = jpos[c, a] + hist (initial 0.5, -0.5): not offset by default_pos
    np.testing.assert_allclose(out.position, [3.5, 0.5])
    np.testing.assert_allclose(out.kp, [10.4, 10.4])   # 10 + cmd vx
    np.testing.assert_allclose(out.kd, [1.9, 1.9])     # 1 + quat w (qw is the last element)
    out = ctrl.step(_state(), _vel(0.0))
    # hist fed back: [0.5, -0.5] + ang_vel x 0.25 = [0.75, -0.25]
    np.testing.assert_allclose(out.position, [3.75, 0.75])
    ctrl.reset()
    np.testing.assert_allclose(ctrl.step(_state(), _vel(0.0)).position, [3.5, 0.5])


def test_runner_is_stateful_and_remote_refuses_it(tmp_path):
    from hiwbc.remote import make_remote

    ctrl = _controller(tmp_path)
    assert ctrl._forward_fn.stateful is True
    ctrl.profile, ctrl.variant = "agile_loco/unitree_h2", "default"
    with pytest.raises(ValueError, match="recurrent"):
        make_remote(ctrl, "tcp://127.0.0.1:1", connect=False)


def test_step_checks_reference(tmp_path):
    ctrl = _controller(tmp_path)
    with pytest.raises(ValueError, match="VELOCITY"):
        ctrl.step(_state(), Reference(ReferenceKind.MOTION_FRAMES, value=np.zeros(2)))
    with pytest.raises(ValueError, match="shape"):
        ctrl.step(_state(), Reference(ReferenceKind.VELOCITY, value=np.zeros(2)))


@pytest.mark.parametrize("change, match", [
    ({"pipeline.configs.frequency": 100.0}, "frequency"),
    ({"models.Stub-v0.inputs.3.shape": [1, 5]}, "shape"),
    ({"models.Stub-v0.inputs.4.element_names": [["a_joint", "b_joint", "c_joint", "x_joint"]]},
     "different joints"),
    ({"models.Stub-v0.outputs.0.element_names": [["c_joint", "z_joint"]]}, "not over|not all"),
    ({"models.Stub-v0.inputs.1.element_names": [["qw", "qx", "qy", "qz"]]}, "elements"),
    ({"pipeline.feedback_flow": {}}, "neither external nor fed back"),
    ({"pipeline.inputs": {"Stub-v0": ["ang", "quat", "cmd", "jpos"]}}, "external inputs"),
    ({"pipeline.outputs": {"Stub-v0": ["target", "kp"]}}, "pipeline outputs"),
])
def test_read_bundle_refuses(tmp_path, change, match):
    with pytest.raises(BundleError, match=match):
        read_bundle(_bundle(tmp_path, _desc(**change)), frequency=50.0)


def test_read_bundle_refuses_bad_initial_values(tmp_path):
    with pytest.raises(BundleError, match="shape"):
        read_bundle(_bundle(tmp_path, init={f"{NODE}/hist_in": np.zeros((1, 3))}))
    with pytest.raises(BundleError, match="not a feedback input"):
        read_bundle(_bundle(tmp_path, init={f"{NODE}/other": np.zeros((1, 2))}))


def test_read_bundle_checks_sha256(tmp_path):
    desc = _desc()
    desc["models"][NODE]["parameters"]["sha256sum"] = "0" * 64
    with pytest.raises(BundleError, match="sha256"):
        read_bundle(_bundle(tmp_path, desc))


def test_profile_refuses_a_bundle_without_the_h2_joints(tmp_path):
    import yaml

    import hiwbc

    # The stub bundle under the profile's file names: valid, but over 4 joints.
    _onnx(tmp_path / "agile_velocity.onnx")
    _write_safetensors(tmp_path / "agile_velocity_initial_values.safetensors",
                       {f"{NODE}/hist_in": HIST_INIT})
    d = _desc()
    d["models"][NODE]["parameters"]["model_path"] = "agile_velocity.onnx"
    d["pipeline"]["initial_values"] = "agile_velocity_initial_values.safetensors"
    (tmp_path / "agile_velocity.yaml").write_text(yaml.safe_dump(d))
    with pytest.raises(BundleError, match="H2's 31 joints"):
        hiwbc.load("agile_loco/unitree_h2", checkpoint_dir=str(tmp_path))


# ----- the released bundle (skipped without it) -------------------------------------
def _real():
    from hiwbc.configs.agile_loco.unitree_h2 import AGILE_MODELS, FILES

    d = Path(AGILE_MODELS).expanduser()
    if not all((d / f).is_file() for f in FILES):
        pytest.skip(f"AGILE H2 bundle not in {d}")
    pytest.importorskip("onnxruntime")
    return d


def test_real_bundle_layout():
    from hiwbc.configs.agile_loco.unitree_h2 import H2_JOINT_NAMES

    b = read_bundle(_real() / "agile_velocity.yaml", frequency=50.0)
    assert len(b.state_joints) == 31 and len(b.action_joints) == 14
    assert sorted(j.removesuffix("_joint") for j in b.state_joints) == sorted(H2_JOINT_NAMES)
    assert {k: v.shape for k, v in b.initial.items()} == {
        "h_policy_actions_in": (5, 1, 14), "h_policy_base_ang_vel_in": (5, 1, 3),
        "h_policy_controlled_joint_pos_in": (5, 1, 14), "h_policy_controlled_joint_vel_in": (5, 1, 14),
        "h_policy_projected_gravity_in": (5, 1, 3), "h_policy_velocity_commands_in": (5, 1, 3),
        "last_action_in": (1, 14)}


def test_real_profile_stands_near_default():
    import hiwbc

    _real()
    ctrl = hiwbc.load("agile_loco/unitree_h2")
    assert ctrl.num_actions == 14 and len(ctrl.obs_joint_names) == 31
    assert ctrl._forward_fn.stateful
    pos = np.zeros(31, np.float32)
    for i, n in enumerate(ctrl.obs_joint_names):
        if n in ctrl.joint_names:
            pos[i] = ctrl.default_pos[ctrl.joint_names.index(n)]
    st = ControllerState(dof_pos=pos, dof_vel=np.zeros(31, np.float32),
                         base_quat=np.array([0, 0, 0, 1], np.float32), base_ang_vel=np.zeros(3, np.float32))
    ctrl.reset()
    out = ctrl.step(st, _vel(0.0))
    assert np.abs(out.position - ctrl.default_pos).max() < 0.5
    np.testing.assert_allclose(out.kp, ctrl.kp)   # the bundle sends its default gains
    np.testing.assert_allclose(out.kd, ctrl.kd)
