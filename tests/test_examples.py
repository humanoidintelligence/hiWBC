"""examples/: the files exist, load, and leak nothing local.

``step_controller.py`` needs only the core install, so it runs in full. The others need
MuJoCo and checkpoints: their robot configs are loaded and resolved (the ``wbc`` layer,
its profile, the shipped ``defaults``) without connecting, and ``sim_walk.py --list``
runs. A full sim run of each is done by hand (see examples/README.md).
"""

from __future__ import annotations

import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

import hiwbc

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
LISTED = re.compile(r"\[`([^`]+)`\]\(\1\)")


def test_readme_lists_every_example_and_only_those():
    for readme in ("README.md", "README.zh-CN.md"):
        listed = set(LISTED.findall((EXAMPLES / readme).read_text()))
        files = {p.name for p in EXAMPLES.iterdir() if p.suffix in (".py", ".yaml")}
        assert listed == files, readme


def test_no_local_paths_addresses_or_keys():
    bad = re.compile(r"/home/|~/Workspace|anaconda|miniconda|conda activate|docs-dev|scratch/"
                     r"|(?<![\d.])(?!127\.0\.0\.1|0\.0\.0\.0)\d{1,3}(\.\d{1,3}){3}(?![\d.])"
                     r"|api[_-]?key|token\s*[:=]|password", re.IGNORECASE)
    for p in sorted(EXAMPLES.iterdir()):
        for i, line in enumerate(p.read_text().splitlines(), 1):
            assert not bad.search(line), f"{p.name}:{i}: {line}"


def test_step_controller_runs(capsys):
    runpy.run_path(str(EXAMPLES / "step_controller.py"), run_name="__main__")
    assert "PD position target: (12,)" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["g1_sonic_walk.py", "sim_walk.py"])
def test_robot_examples_compile_and_name_shipped_configs(name):
    src = (EXAMPLES / name).read_text()
    compile(src, name, "exec")
    for cfg in re.findall(r'make_robot\("([^"]+)"\)', src):
        assert cfg in hiwbc.robot_configs(), cfg


def test_sim_walk_lists_the_shipped_configs():
    pytest.importorskip("hirobot")
    out = subprocess.run([sys.executable, str(EXAMPLES / "sim_walk.py"), "--list"],
                         capture_output=True, text=True, check=True).stdout
    names = [line.split(":", 1)[0] for line in out.splitlines()]
    assert names == list(hiwbc.robot_configs())


@pytest.mark.parametrize("name, profile, extra", [
    ("g1_sonic_remote.yaml", "sonic/unitree_g1", {"runtime": "remote", "endpoint": "tcp://127.0.0.1:5555"}),
    ("g1_blinkmimic.yaml", "blinkmimic/unitree_g1", {"checkpoint": "~/.cache/hiwbc/blinkmimic/policy.pt"}),
])
def test_robot_configs_resolve(name, profile, extra):
    """The YAML loads through hiRobot (defaults found by name) with the wbc layer intended."""
    config = pytest.importorskip("hirobot.loading.config")
    cfg = config.load_config(str(EXAMPLES / name))
    wbc = [layer for layer in cfg["layers"] if layer["type"] == "wbc"]
    assert len(wbc) == 1 and wbc[0]["profile"] == profile
    assert profile in hiwbc.available_profiles()
    for key, value in extra.items():
        assert wbc[0][key] == value, key
    assert "defaults" not in cfg and "assembly" in cfg   # the shipped defaults were found and merged
