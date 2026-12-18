"""Controller implementations, one package per controller (named as registered).

Each package holds robot-agnostic code only; robot values live in ``hiwbc.configs``.
Importing this package registers every controller under its name.
"""

from . import (  # noqa: F401  (import for side-effect registration)
    agile_loco,
    amo_loco,
    anchor,
    asap_tracker,
    beni_loco,
    beyondmimic_tracker,
    blinkmimic,
    echo,
    engineai_loco,
    kungfubot_tracker,
    manager_policy,
    microduck_loco,
    protomotions_tracker,
    roboparty_loco,
    smooth_loco,
    sonic,
    supermimic,
    twist_tracker,
    unitree_loco,
)
