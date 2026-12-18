"""``anchor/unitree_g1``: Anchor 1 (``anchor_1_release_v0``) on the 29-DoF G1.

Weights: Hugging Face ``ArchonRobotics/anchor``, a tarball (CC BY-NC 4.0, non-commercial
use only). ``python -m hiwbc.setup anchor/unitree_g1`` prints the download and unpack
commands (it does not unpack archives) and downloads the nine offline motions
(Apache-2.0) itself. Layout under ``checkpoint_dir``::

    anchor_1_release_v0/encoder.onnx, decoder.onnx   # from the tarball
    motions/<id>_<slug>/hprime.npz                    # data/offline/anchor_1_release_v0/

The G1 tables (gains, action scale, default pose, IsaacLab order) are SONIC's: Anchor's
``policy_parameters.hpp`` computes the same values (within float32 round-off).
FK uses hiRobot's G1 MJCF, which matches Anchor's ``g1_29dof_validated_v1.xml`` on the
five points to 5e-7 m.

Variants pick the feedback source, fixed for a run: ``reference`` (default, the error
terms are computed against the commanded targets) and ``reconstructed`` (against
targets the decoder reconstructs from the token; this one also takes ``MOTION_LATENT``).
"""

from __future__ import annotations

import os

from ...registry import register_profile
from ..kungfubot_tracker.unitree_g1 import G1_MJCF
from ..sonic.unitree_g1 import G1_ACTION_SCALE, G1_DEFAULT_POS, G1_JOINT_NAMES, G1_KD, G1_KP

ANCHOR_CHECKPOINTS = "~/.cache/hiwbc/anchor"
MODEL_DIR = "anchor_1_release_v0"

#: Offline recordings: behavior name -> (title, file under ``motions/``).
ANCHOR_MOTIONS = {
    "side_steps": ("Side Steps", "01_side_steps/hprime.npz"),
    "repeated_kneel": ("Repeated Single-Knee Kneeling", "02_repeated_kneel/hprime.npz"),
    "bend_reach": ("Bend and Reach", "03_bend_reach/hprime.npz"),
    "squat": ("Squat", "04_squat/hprime.npz"),
    "squat_walk": ("Squat Walk", "05_squat_walk/hprime.npz"),
    "one_hand_floor_touch": ("One-Hand Floor Touch", "06_one_hand_floor_touch/hprime.npz"),
    "single_knee_kneel": ("Single-Knee Kneel", "07_single_knee_kneel/hprime.npz"),
    "arms_out_ankle_touch": ("Arms-Out Ankle Touch", "08_arms_out_ankle_touch/hprime.npz"),
    "toe_tap": ("Toe Tap", "09_toe_tap/hprime.npz"),
}

VARIANTS = {"reference": {"error_source": "reference"},
            "reconstructed": {"error_source": "reconstructed"}}


def _files(options: dict) -> dict[str, str]:
    root = os.path.expanduser(options["checkpoint_dir"])
    files = {"encoder": os.path.join(root, MODEL_DIR, "encoder.onnx"),
             "decoder": os.path.join(root, MODEL_DIR, "decoder.onnx")}
    if options["motions"]:
        files.update({name: os.path.join(root, "motions", rel)
                      for name, (_, rel) in ANCHOR_MOTIONS.items()})
    return files


def _info(v: dict, options: dict) -> dict:
    return {"joint_names": G1_JOINT_NAMES, "files": list(_files(options).values())}


def _build(v: dict, options: dict):
    from ...controllers._bodyfk import load_kinematics
    from ...controllers.anchor import AnchorController, load_hprime
    from ...runtime import load_onnx_runner
    from .._common import checkpoint

    files = _files(options)
    motions = {}
    for name, (title, _) in ANCHOR_MOTIONS.items() if options["motions"] else ():
        pos, quat, fps = load_hprime(checkpoint(files[name]))
        if fps != 50.0:
            raise ValueError(f"{files[name]}: recorded at {fps} Hz, the controller runs at 50 Hz")
        motions[name] = (title, pos, quat)
    run = {k: load_onnx_runner(str(checkpoint(files[k])), providers=options["providers"])
           for k in ("encoder", "decoder")}
    # Loaded now, so a missing MJCF fails at load(), not on the first tick.
    kinematics = load_kinematics(os.path.expanduser(options["mjcf"]))
    ctrl = AnchorController(
        encoder_fn=run["encoder"], decoder_fn=run["decoder"], kinematics=kinematics,
        joint_names=G1_JOINT_NAMES, default_pos=G1_DEFAULT_POS, action_scale=G1_ACTION_SCALE,
        kp=G1_KP, kd=G1_KD, error_source=v["error_source"], motions=motions)
    ctrl.reset()
    return ctrl


register_profile(
    "anchor/unitree_g1",
    build=_build,
    variants=VARIANTS,
    default_options={"checkpoint_dir": ANCHOR_CHECKPOINTS, "providers": None, "motions": True,
                     "mjcf": G1_MJCF},
    description="Archon Robotics Anchor 1 five-point tracker on the 29-DoF G1 (weights CC BY-NC 4.0)",
    info=_info,
)
