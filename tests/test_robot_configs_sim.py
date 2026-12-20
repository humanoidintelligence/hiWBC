"""Each shipped loco config opens in hiRobot, stands 2 s and walks 4 s at vx 0.3.

Skips a config whose hiRobot config, MJCF or policy is missing. RP1's model is not in
hirobot-assets: ROBOPARTY_RP1_MJCF points at a clone (the config's header comment).
"""

import os
from pathlib import Path

import numpy as np
import pytest

hirobot = pytest.importorskip("hirobot")
pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")
from hirobot import Action, ControlMode, make_robot

from hiwbc import profile_info, robot_configs

#: config -> base height under which it counts as fallen (standing height ~0.11 m for
#: Beni, 0.115 m for Microduck, 0.35 m for Go2, 0.75-0.82 m for the humanoids).
LOCO = {"mondo_beni_loco": 0.07, "engineai_pm01_loco": 0.5, "engineai_t800_loco": 0.65,
        "roboparty_rpo_loco": 0.5, "roboparty_rp1_loco": 0.5, "unitree_h2_agile_loco": 0.8,
        "pollen_microduck_loco": 0.08, "unitree_go2_loco": 0.2}


def _open(name):
    from hirobot.loading.config import load_config

    layer = load_config(str(robot_configs()[name]))["layers"][0]
    missing = profile_info(layer["profile"], layer)["missing_files"]
    if missing:
        pytest.skip(f"{name}: {missing[0]} not downloaded")
    overrides = None
    if name == "roboparty_rp1_loco" and os.environ.get("ROBOPARTY_RP1_MJCF"):
        overrides = {"body": {"model": {"mjcf": os.environ["ROBOPARTY_RP1_MJCF"]}}}
    try:
        return make_robot(str(robot_configs()[name]), overrides=overrides)
    except (KeyError, ValueError, FileNotFoundError) as e:
        pytest.skip(f"hiRobot cannot build {name}: {e}")


def test_loco_configs_are_shipped():
    assert set(LOCO) <= set(robot_configs())


@pytest.mark.parametrize("name", sorted(LOCO))
def test_stands_then_walks(name):
    robot = _open(name)
    try:
        robot.connect()
    except FileNotFoundError as e:
        pytest.skip(f"{name}: {e}")
    try:
        dt = float(robot.dt)
        zs = []
        # RP1 stands in place for ~2 s after vx 0.3 starts, then walks (0.48 m in 4 s).
        # H2 AGILE stalls at vx 0.3 in MuJoCo after ~0.4 m (docs/guides/locomotion.md
        # #agile_loco), so it walks at vx 0.5 (1.0 m in 4 s).
        vx = 0.5 if name == "unitree_h2_agile_loco" else 0.3
        for cmd, seconds in (((0.0, 0.0, 0.0), 2.0), ((vx, 0.0, 0.0), 4.0)):
            start = np.asarray(robot.get_observation().base_position[:2]).copy()
            for _ in range(round(seconds / dt)):
                robot.send_action(Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.asarray(cmd)))
                zs.append(float(robot.get_observation().base_position[2]))
        moved = float(np.linalg.norm(robot.get_observation().base_position[:2] - start))
    finally:
        robot.disconnect()
    assert min(zs) > LOCO[name], f"{name}: base dropped to {min(zs):.3f} m"
    assert moved > 0.3, f"{name}: moved {moved:.2f} m in 4 s at vx {vx}"


def test_rp1_header_names_the_override():
    text = Path(robot_configs()["roboparty_rp1_loco"]).read_text()
    assert "rp1_description" in text and "overrides" in text
