"""roboparty_loco closed loop on hiRobot's roboparty_{rpo,rp1}_mujoco through WbcRobot.

Skips unless hiRobot has the config, the MJCF is found and the policy is downloaded.
The MJCF is where hiRobot's configs read it, or the environment says:

    ROBOPARTY_RPO_MJCF   default ~/.cache/hirobot/assets/roboparty/rpo_description/mjcf/rpo_hirobot.xml
                         (``HIROBOT_ASSETS_REPO=artpli/hirobot-assets hirobot assets fetch roboparty_rpo``)
    ROBOPARTY_RP1_MJCF   default ~/.cache/hirobot/assets/roboparty/rp1_description/mjcf/rp1_flat.xml
                         (not in hirobot-assets: clone rp1_description@93cf6cd, see hiRobot's
                         docs/setup/roboparty_rp1.md)

and the policies from ``HIWBC_ROBOPARTY_MODELS`` (default ``~/.cache/hiwbc/roboparty``).
"""

import os
from pathlib import Path

import numpy as np
import pytest

hirobot = pytest.importorskip("hirobot")
pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")
from hirobot import Action, ControlMode, make_robot

from hiwbc import load
from hiwbc.configs.roboparty_loco._common import ROBOPARTY_MODELS
from hiwbc.robot import WbcRobot

MODELS = Path(ROBOPARTY_MODELS).expanduser()
ASSETS = Path("~/.cache/hirobot/assets/roboparty").expanduser()
CASES = {  # profile robot -> (hiRobot config, MJCF variable, hiRobot's MJCF, a policy file)
    "rpo": ("roboparty_rpo_mujoco", "ROBOPARTY_RPO_MJCF",
            ASSETS / "rpo_description/mjcf/rpo_hirobot.xml", "rpo/policy.onnx"),
    "rp1": ("roboparty_rp1_mujoco", "ROBOPARTY_RP1_MJCF",
            ASSETS / "rp1_description/mjcf/rp1_flat.xml", "rp1/policy.onnx"),
}


def _inner(robot):
    config, env, default_mjcf, policy = CASES[robot]
    mjcf = os.environ.get(env)
    if not Path(mjcf or default_mjcf).expanduser().is_file():
        pytest.skip(f"no MJCF at {mjcf or default_mjcf} (set {env} or fetch the model)")
    if not (MODELS / policy).is_file():
        pytest.skip(f"{MODELS / policy} not downloaded")
    overrides = {"body": {"model": {"mjcf": mjcf}}} if mjcf else None
    try:
        return make_robot(config, overrides=overrides, sim={"realtime": False})
    except (KeyError, ValueError, FileNotFoundError) as e:
        pytest.skip(f"hiRobot cannot build {config}: {e}")


def _tilt_deg(q):
    x, y = q[0], q[1]
    return float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))))


@pytest.mark.parametrize("robot", ["rpo", "rp1"])
def test_sim_starts_in_the_default_pose(robot):
    """start_seconds=0 is only safe if the sim's home is the controller's default pose."""
    inner = _inner(robot)
    inner.connect()
    try:
        ctrl = load(f"roboparty_loco/{robot}")
        names = list(inner.embodiment.joint_names)
        home = np.asarray(inner.get_observation().joint_pos)[[names.index(n) for n in ctrl.joint_names]]
        np.testing.assert_allclose(home, ctrl.default_pos, atol=1e-3)
    finally:
        inner.disconnect()


@pytest.mark.parametrize("robot, variant", [("rpo", "default"), ("rpo", "amp"),
                                            ("rp1", "default"), ("rp1", "rough")])
def test_stands_then_walks_forward(robot, variant):
    r = WbcRobot(_inner(robot), f"roboparty_loco/{robot}", variant=variant, start_seconds=0.0)
    r.connect()
    try:
        z0 = r.get_observation().base_position[2]
        tilts, zs = [], []
        for cmd, seconds in (((0.0, 0.0, 0.0), 2.0), ((0.5, 0.0, 0.0), 3.0)):
            start = r.get_observation().base_position[:2].copy()
            for _ in range(round(seconds / r.dt)):
                r.send_action(Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.asarray(cmd)))
                o = r.get_observation()
                tilts.append(_tilt_deg(o.base_orientation))
                zs.append(o.base_position[2])
        moved = o.base_position[:2] - start
    finally:
        r.disconnect()
    assert min(zs) > 0.9 * z0, f"base dropped to {min(zs):.3f} m from {z0:.3f} m"
    assert max(tilts) < 15.0, f"tilted {max(tilts):.1f} deg"
    assert np.linalg.norm(moved) > 0.5, f"moved {np.linalg.norm(moved):.2f} m in 3 s at 0.5 m/s"
