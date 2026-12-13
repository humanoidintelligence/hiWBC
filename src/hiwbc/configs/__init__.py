"""Built-in robot-specific configs.

- ``<controller>/<robot>.py``: profiles, the trained parameters per controller and
  robot (``hiwbc.load("sonic/unitree_g1")``). Values only, no logic.
- ``robots/<name>.yaml``: hiRobot configs with a ``wbc`` layer, in hiRobot's config
  layout. This package is the ``hirobot.configs`` entry point, so hiRobot finds them
  by name (``make_robot("g1_sonic")``); :func:`robot_configs` lists them.
"""

from __future__ import annotations

from pathlib import Path

_ROBOTS = Path(__file__).with_name("robots")


def robot_configs() -> dict[str, Path]:
    """Name -> path of each robot config shipped with hiWBC, sorted by name.

    Each is a hiRobot config file with a ``wbc`` layer, for ``make_robot(path)``.
    A hiRobot that reads the ``hirobot.configs`` entry points also finds them
    by name (``make_robot("g1_sonic")``).
    Opening one needs the extras and checkpoints its header comment lists.
    """
    return {p.stem: p for p in sorted(_ROBOTS.glob("*.yaml"))}
