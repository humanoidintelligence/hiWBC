"""Read a LEAPP bundle (WBC-AGILE's export) and run it with onnxruntime.

WBC-AGILE (``nvidia-isaac/WBC-AGILE``) exports a policy as a LEAPP bundle
(``scripts/export_policy_leapp.py``): one ONNX, a YAML that describes it and a
safetensors file of initial values. The ONNX computes the observation itself from
raw robot state, so the deployment feeds state, not an observation vector. Its
history buffers live outside the graph: every ``*_out`` named in the YAML's
``pipeline.feedback_flow`` is fed back into its ``*_in`` on the next call, and the
safetensors file holds what they start from (upstream ``leapp.InferenceManager``
``run_policy`` / ``reset``, and ``agile/sim2mujoco/leapp.py``).

:func:`read_bundle` checks the YAML against what :class:`AgileLocoController` feeds
and refuses a bundle it cannot run exactly; :func:`load_bundle_runner` builds the
``forward_fn``. Neither uses the ``leapp`` package. ``yaml`` (a hiRobot dependency)
and ``onnxruntime`` are imported only here, when a bundle is loaded.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: The external inputs the controller feeds, by ``isaaclab_connection``, in the
#: order ``AgileLocoController.observe`` returns them.
INPUT_CONNECTIONS = (
    "state:robot:root_ang_vel_b",
    "state:robot:root_quat_w",
    "command:base_velocity",
    "state:robot:joint_pos",
    "state:robot:joint_vel",
)
#: Element names the controller assumes for the non-joint inputs.
INPUT_ELEMENTS = {
    "state:robot:root_ang_vel_b": ["x", "y", "z"],
    "state:robot:root_quat_w": ["qx", "qy", "qz", "qw"],
    "command:base_velocity": ["lin_vel_x", "lin_vel_y", "ang_vel_z"],
}
#: The pipeline outputs, by ``kind``, in the order the runner returns them.
OUTPUT_KINDS = ("target/joint/position", "kp", "kd")


class BundleError(ValueError):
    """The bundle is not one this controller runs exactly."""


@dataclass(frozen=True)
class Bundle:
    """What :func:`read_bundle` found in a LEAPP YAML (one model, checked)."""

    onnx_path: Path
    node: str
    frequency: float
    #: External input names, in :data:`INPUT_CONNECTIONS` order.
    inputs: tuple[str, ...]
    #: Output names, in :data:`OUTPUT_KINDS` order.
    outputs: tuple[str, ...]
    #: Feedback: input name -> the output fed back into it.
    feedback: dict[str, str]
    #: Feedback input name -> its value after a reset (shape as in the YAML).
    initial: dict[str, np.ndarray]
    #: Joints of ``joint_pos`` / ``joint_vel`` (the model's names), in input order.
    state_joints: tuple[str, ...]
    #: Joints the model drives (``joint_pos`` output), in output order.
    action_joints: tuple[str, ...]
    #: ``agile.articulations.robot``: joint name -> default pos / stiffness / damping.
    defaults: dict[str, tuple[float, float, float]] = field(default_factory=dict)


def read_safetensors(path: str | Path) -> dict[str, np.ndarray]:
    """A safetensors file's float32 tensors (8-byte header length, JSON header, data)."""
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise BundleError(f"{path}: not a safetensors file")
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + n])
    data = raw[8 + n:]
    out = {}
    for key, desc in header.items():
        if key == "__metadata__":
            continue
        if desc.get("dtype") != "F32":
            raise BundleError(f"{path}: {key} is {desc.get('dtype')}, only F32 is read")
        start, end = desc["data_offsets"]
        a = np.frombuffer(data[start:end], dtype="<f4")
        out[key] = a.reshape(desc["shape"]).astype(np.float32)
    return out


def _names(desc: Mapping) -> list[str]:
    names = desc.get("element_names") or []
    if names and isinstance(names[0], list):
        names = names[0]
    return [str(n) for n in names]


def _shape(desc: Mapping) -> list[int]:
    shape = desc.get("shape", [])
    return json.loads(shape) if isinstance(shape, str) else [int(d) for d in shape]


def read_bundle(yaml_path: str | Path, *, frequency: float | None = None,
                check_sha256: bool = True) -> Bundle:
    """Read and check a LEAPP YAML; raise :class:`BundleError` on anything unexpected.

    Checks: one model node with an ONNX backend (sha256 as recorded, if
    ``check_sha256``); exactly the external inputs of :data:`INPUT_CONNECTIONS`, with
    their element names and shapes; ``joint_pos`` / ``joint_vel`` over the same
    joints; the three outputs of :data:`OUTPUT_KINDS` over the same driven joints,
    all of them in the state joints; every other model input fed back from an output
    of the same shape, with an initial value of that shape; ``pipeline.configs.
    frequency`` equal to ``frequency`` when given.
    """
    import yaml

    yaml_path = Path(yaml_path)
    desc = yaml.safe_load(yaml_path.read_text())
    if not isinstance(desc, dict) or not {"models", "pipeline"} <= set(desc):
        raise BundleError(f"{yaml_path}: not a LEAPP description (no models / pipeline)")
    models, pipe = desc["models"], desc["pipeline"]
    if len(models) != 1:
        raise BundleError(f"{yaml_path}: {len(models)} model nodes; one is supported")
    (node, model), = models.items()
    params = model.get("parameters", {})
    if params.get("backend") != "onnx":
        raise BundleError(f"{yaml_path}: backend {params.get('backend')!r}, expected 'onnx'")
    onnx_path = yaml_path.parent / params["model_path"]
    if check_sha256 and params.get("sha256sum"):
        got = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
        if got != params["sha256sum"]:
            raise BundleError(f"{onnx_path}: sha256 {got} does not match the YAML's "
                              f"{params['sha256sum']}")
    freq = float((pipe.get("configs") or {}).get("frequency") or 0.0)
    if freq <= 0:
        raise BundleError(f"{yaml_path}: no positive pipeline.configs.frequency")
    if frequency is not None and abs(freq - frequency) > 1e-9:
        raise BundleError(f"{yaml_path}: control frequency {freq} Hz, expected {frequency} Hz")

    ins = {d["name"]: d for d in model["inputs"]}
    outs = {d["name"]: d for d in model["outputs"]}
    # pipeline.inputs / outputs: node -> bare tensor names (leapp.py _external_input_bindings).
    external = [str(n) for n in (pipe.get("inputs") or {}).get(node, [])]
    by_conn = {}
    for name in external:
        conn = ins.get(name, {}).get("isaaclab_connection")
        if conn not in INPUT_CONNECTIONS or conn in by_conn:
            raise BundleError(f"{yaml_path}: external input {name!r} ({conn}) is not one of "
                              f"{list(INPUT_CONNECTIONS)}, or repeats one")
        by_conn[conn] = name
    if set(by_conn) != set(INPUT_CONNECTIONS):
        raise BundleError(f"{yaml_path}: external inputs {sorted(by_conn)}, expected "
                          f"{sorted(INPUT_CONNECTIONS)}")
    inputs = tuple(by_conn[c] for c in INPUT_CONNECTIONS)
    for conn, want in INPUT_ELEMENTS.items():
        d = ins[by_conn[conn]]
        if _names(d) != want or _shape(d) != [1, len(want)]:
            raise BundleError(f"{yaml_path}: input {d['name']} has elements {_names(d)} and "
                              f"shape {_shape(d)}, expected {want} and [1, {len(want)}]")
    state_joints = _names(ins[by_conn["state:robot:joint_pos"]])
    if _names(ins[by_conn["state:robot:joint_vel"]]) != state_joints:
        raise BundleError(f"{yaml_path}: joint_pos and joint_vel inputs list different joints")
    for conn in ("state:robot:joint_pos", "state:robot:joint_vel"):
        if _shape(ins[by_conn[conn]]) != [1, len(state_joints)] or not state_joints:
            raise BundleError(f"{yaml_path}: {by_conn[conn]} shape does not match its "
                              f"{len(state_joints)} joint names")
    if len(set(state_joints)) != len(state_joints):
        raise BundleError(f"{yaml_path}: the state inputs repeat a joint")

    pipe_outs = [str(n) for n in (pipe.get("outputs") or {}).get(node, [])]
    by_kind = {outs[n].get("kind"): n for n in pipe_outs if n in outs}
    if set(by_kind) != set(OUTPUT_KINDS) or len(pipe_outs) != len(OUTPUT_KINDS):
        raise BundleError(f"{yaml_path}: pipeline outputs {pipe_outs} (kinds "
                          f"{sorted(map(str, by_kind))}), expected kinds {list(OUTPUT_KINDS)}")
    outputs = tuple(by_kind[k] for k in OUTPUT_KINDS)
    action_joints = _names(outs[outputs[0]])
    for name in outputs:
        if _names(outs[name]) != action_joints or _shape(outs[name]) != [1, len(action_joints)]:
            raise BundleError(f"{yaml_path}: output {name} is not over the {len(action_joints)} "
                              f"joints of {outputs[0]}")
    if not action_joints or not set(action_joints) <= set(state_joints):
        raise BundleError(f"{yaml_path}: driven joints {action_joints} not all in the state joints")

    feedback = {}
    for src, targets in (pipe.get("feedback_flow") or {}).items():
        for dst in targets:
            o, i = src.split("/", 1), dst.split("/", 1)
            if o[0] != node or i[0] != node or o[1] not in outs or i[1] not in ins:
                raise BundleError(f"{yaml_path}: feedback {src} -> {dst} is not within {node}")
            if _shape(outs[o[1]]) != _shape(ins[i[1]]):
                raise BundleError(f"{yaml_path}: feedback {src} -> {dst} changes shape")
            feedback[i[1]] = o[1]
    rest = set(ins) - set(inputs)
    if set(feedback) != rest:
        raise BundleError(f"{yaml_path}: inputs {sorted(rest - set(feedback))} are neither "
                          f"external nor fed back")
    initial = {n: np.zeros(_shape(ins[n]), np.float32) for n in feedback}
    if pipe.get("initial_values"):
        for key, value in read_safetensors(yaml_path.parent / pipe["initial_values"]).items():
            n = key.split("/", 1)[1] if "/" in key else key
            if not key.startswith(node + "/") or n not in initial:
                raise BundleError(f"{yaml_path}: initial value {key} is not a feedback input")
            if list(value.shape) != list(initial[n].shape):
                raise BundleError(f"{yaml_path}: initial value {key} has shape "
                                  f"{list(value.shape)}, expected {list(initial[n].shape)}")
            initial[n] = value

    robot = ((desc.get("agile") or {}).get("articulations") or {}).get("robot") or {}
    defaults = {}
    names = robot.get("joint_names") or []
    cols = [robot.get(k) or [] for k in
            ("default_joint_pos", "default_joint_stiffness", "default_joint_damping")]
    if names and all(len(c) == len(names) for c in cols):
        defaults = {n: (float(p), float(k), float(d)) for n, p, k, d in zip(names, *cols)}
    return Bundle(onnx_path=onnx_path, node=node, frequency=freq, inputs=inputs,
                  outputs=outputs, feedback=feedback, initial=initial,
                  state_joints=tuple(state_joints), action_joints=tuple(action_joints),
                  defaults=defaults)


def load_bundle_runner(bundle: Bundle, *, providers: Sequence[str] | None = None,
                       num_threads: int | None = 1) -> Callable:
    """The ``forward_fn`` of a checked bundle.

    It takes the tuple of :data:`INPUT_CONNECTIONS` arrays (each reshaped to its
    model input), runs the ONNX, keeps the feedback outputs for the next call and
    returns ``[target, kp, kd]`` concatenated (``3 * len(bundle.action_joints)``).
    ``reset()`` puts the feedback back to the bundle's initial values
    (``Controller.reset()`` calls it). The runner is ``stateful``, so
    ``runtime="remote"`` refuses it.
    """
    import onnxruntime as ort

    opts = ort.SessionOptions()
    if num_threads is not None:
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = num_threads
    session = ort.InferenceSession(
        str(bundle.onnx_path), sess_options=opts,
        providers=list(providers) if providers else ["CPUExecutionProvider"])
    model_in = {i.name: i.shape for i in session.get_inputs()}
    model_out = [o.name for o in session.get_outputs()]
    want_in = set(bundle.inputs) | set(bundle.feedback)
    if set(model_in) != want_in:
        raise BundleError(f"{bundle.onnx_path}: model inputs {sorted(model_in)} do not match "
                          f"the YAML's {sorted(want_in)}")
    missing = [o for o in (*bundle.outputs, *bundle.feedback.values()) if o not in model_out]
    if missing:
        raise BundleError(f"{bundle.onnx_path}: no model output named {missing}")
    shapes = {n: [d if isinstance(d, int) and d > 0 else 1 for d in model_in[n]]
              for n in bundle.inputs}
    fb_in = list(bundle.feedback)
    wanted = [*bundle.outputs, *(bundle.feedback[n] for n in fb_in)]
    held: dict[str, np.ndarray] = {}

    def reset() -> None:
        held.clear()
        held.update({n: v.copy() for n, v in bundle.initial.items()})

    reset()

    def run(obs) -> np.ndarray:
        if not isinstance(obs, tuple) or len(obs) != len(bundle.inputs):
            raise ValueError(f"expected a tuple of {len(bundle.inputs)} inputs {bundle.inputs}")
        feed = {n: np.asarray(x, np.float32).reshape(shapes[n])
                for n, x in zip(bundle.inputs, obs)}
        feed.update(held)
        result = session.run(wanted, feed)
        k = len(bundle.outputs)
        for name, value in zip(fb_in, result[k:]):
            held[name] = np.asarray(value, np.float32)
        return np.concatenate([np.asarray(r, np.float32).reshape(-1) for r in result[:k]])

    run.reset = reset
    run.stateful = True
    return run
