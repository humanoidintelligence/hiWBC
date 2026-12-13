"""``manager_policy`` on the Unitree G1 (29 joints): mjlab exports.

``hiwbc.load("manager_policy/unitree_g1", path="policy.onnx")`` loads an ONNX that
mjlab exported (``Mjlab-Velocity-Flat-Unitree-G1`` and other tasks whose actor
terms are registered, see :mod:`hiwbc.controllers.manager_policy`). The observation
layout, joint table and gains come from the file's metadata; this profile adds
what the export does not record:

* the control rate, 50 Hz (mjlab's G1 tasks: 0.005 s physics x decimation 4,
  ``tasks/velocity/velocity_env_cfg.py``);
* the IMU position: mjlab's ``base_lin_vel`` / ``base_ang_vel`` are sensors at the
  ``imu_in_pelvis`` site, ``(0.04525, 0, -0.08339)`` m from the pelvis origin
  (``asset_zoo/robots/unitree_g1/xmls/g1.xml``);
* the default pose and action scale at full precision (the export rounds to 3
  decimals; ``action_scale`` is off by up to 5e-4 rad). They are mjlab's G1
  constants (``asset_zoo/robots/unitree_g1/g1_constants.py``), used only when they
  agree with the file's metadata to within that rounding, so a policy trained with
  other values is refused rather than run with the wrong ones.

There are no published mjlab G1 weights: train one with mjlab, export it and pass
``path=``, or put it at ``$HIWBC_MJLAB_MODELS/g1_velocity.onnx`` (default
``~/.cache/hiwbc/mjlab``).
"""

from __future__ import annotations

import math
import os

import numpy as np

from ...controllers.manager_policy import ManagerPolicyController, MetadataError
from ...registry import register_profile
from ...runtime import load_onnx_runner, read_onnx_metadata
from .._common import checkpoint, files_info
from ..echo.default import G1_29

#: IMU site of mjlab's G1 in the pelvis frame (m).
G1_IMU_IN_PELVIS = (0.04525, 0.0, -0.08339)


def _armature(rotor, gear):   # mjlab utils/actuator.py reflected_inertia_from_two_stage_planetary
    return rotor[0] * (gear[1] * gear[2]) ** 2 + rotor[1] * gear[2] ** 2 + rotor[2]


def _mjlab_g1_action_scale() -> np.ndarray:
    """mjlab's ``G1_ACTION_SCALE`` (0.25 x effort limit / stiffness), G1 joint order."""
    wn = 10 * 2.0 * 3.1415926535   # NATURAL_FREQ as mjlab writes it
    motors = {   # armature, effort limit
        "5020": (_armature((0.139e-4, 0.017e-4, 0.169e-4), (1, 1 + 46 / 18, 1 + 56 / 16)), 25.0),
        "7520_14": (_armature((0.489e-4, 0.098e-4, 0.533e-4), (1, 4.5, 1 + 48 / 22)), 88.0),
        "7520_22": (_armature((0.489e-4, 0.109e-4, 0.738e-4), (1, 4.5, 5)), 139.0),
        "4010": (_armature((0.068e-4, 0.0, 0.0), (1, 5, 5)), 5.0),
    }

    def scale(motor, n=1):   # waist pitch / roll and ankles: two 5020s (x2 effort, x2 stiffness)
        arm, effort = motors[motor]
        return 0.25 * (effort * n) / (arm * n * wn**2)

    by_joint = {"hip_pitch": scale("7520_14"), "hip_roll": scale("7520_22"),
                "hip_yaw": scale("7520_14"), "knee": scale("7520_22"),
                "ankle_pitch": scale("5020", 2), "ankle_roll": scale("5020", 2),
                "waist_yaw": scale("7520_14"), "waist_roll": scale("5020", 2),
                "waist_pitch": scale("5020", 2), "shoulder_pitch": scale("5020"),
                "shoulder_roll": scale("5020"), "shoulder_yaw": scale("5020"),
                "elbow": scale("5020"), "wrist_roll": scale("5020"),
                "wrist_pitch": scale("4010"), "wrist_yaw": scale("4010")}
    return np.array([by_joint[n.removeprefix("left_").removeprefix("right_")] for n in G1_29])


#: mjlab's ``KNEES_BENT_KEYFRAME`` (the G1 tasks' default pose), G1 joint order.
_KNEES_BENT = {"hip_pitch": -0.312, "knee": 0.669, "ankle_pitch": -0.363, "elbow": 0.6,
               "shoulder_pitch": 0.2, "left_shoulder_roll": 0.2, "right_shoulder_roll": -0.2}
G1_MJLAB_TABLE = {
    "default_pos": [_KNEES_BENT.get(n, _KNEES_BENT.get(n.split("_", 1)[1], 0.0)) for n in G1_29],
    "action_scale": _mjlab_g1_action_scale().tolist(),
}
assert all(math.isfinite(x) for x in G1_MJLAB_TABLE["action_scale"])

#: Where the default variant looks for its ONNX; ``path=`` loads any other file.
MJLAB_MODELS = os.environ.get("HIWBC_MJLAB_MODELS", "~/.cache/hiwbc/mjlab")
VARIANTS = {
    # The G1 velocity task (Mjlab-Velocity-Flat-Unitree-G1); other registered tasks
    # load the same way with path=.
    "default": {"checkpoint": "g1_velocity.onnx"},
}


def _path(v: dict, options: dict) -> str:
    return options["path"] or os.path.join(MJLAB_MODELS, v["checkpoint"])


def build(v: dict, options: dict) -> ManagerPolicyController:
    path = checkpoint(_path(v, options))
    meta, inputs, outputs = read_onnx_metadata(path)
    if list(inputs) != ["obs"] or len(outputs) != 1:
        raise MetadataError(f"{path}: expected one input 'obs' and one output, got "
                            f"inputs {list(inputs)}, outputs {list(outputs)}")
    obs_dim, act_dim = inputs["obs"][-1], next(iter(outputs.values()))[-1]
    # Use mjlab's full-precision G1 constants where the file's joints are the G1 (in
    # any order) and its values round to them; otherwise the metadata's own values.
    table = {}
    names = [n.removesuffix("_joint") for n in meta.get("joint_names", "").split(",")]
    if sorted(names) == sorted(G1_29) and options["full_precision"]:
        idx = [G1_29.index(n) for n in names]
        for key, rounded in (("default_pos", "default_joint_pos"), ("action_scale", "action_scale")):
            full = np.asarray(G1_MJLAB_TABLE[key])[idx]
            got = np.array([float(x) for x in meta.get(rounded, "").split(",")])
            if got.shape == full.shape and np.allclose(got, full, rtol=0, atol=6e-4):
                table[key] = full
    ctrl = ManagerPolicyController(
        metadata=meta, obs_dim=obs_dim, robot_joint_names=G1_29, imu_offset=G1_IMU_IN_PELVIS,
        control_dt=1.0 / options["control_hz"], joint_table=table,
        forward_fn=load_onnx_runner(path, input_names=["obs"], providers=options["providers"]),
    )
    if act_dim != ctrl.num_actions:
        raise MetadataError(f"{path}: the model outputs {act_dim} actions for "
                            f"{ctrl.num_actions} joints in the metadata")
    ctrl.reset()
    return ctrl


register_profile(
    "manager_policy/unitree_g1",
    build=build,
    variants=VARIANTS,
    default_options={"path": None, "control_hz": 50, "full_precision": True, "providers": None},
    description="A G1 policy exported by mjlab, observation laid out from its metadata",
    info=lambda v, o: files_info("", _path(v, o)),
)
