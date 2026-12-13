"""Walk any robot config hiWBC ships, in simulation, on a velocity command.

    python examples/sim_walk.py --list                       # the configs and what each needs
    python examples/sim_walk.py --config g1_unitree_loco --vx 0.5 --seconds 5
    python examples/sim_walk.py --config mondo_beni_loco --vx 1.0 --wz 0.5

Each config needs hiRobot's ``sim`` extra, the robot's model and the policy files;
its header comment lists them, and ``python -m hiwbc.setup <config>`` installs what
can be installed. The command is not clamped: stay inside ``robot.base_velocity_limits``.
"""

import argparse

import numpy as np
from hirobot import Action, ControlMode, make_robot

import hiwbc


def header(path) -> str:
    """The config file's leading comment: what the config is and what it needs."""
    lines = []
    for line in path.read_text().splitlines():
        if not line.startswith("#"):
            break
        lines.append(line.lstrip("# "))
    return " ".join(lines)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default="g1_unitree_loco", help="a name from --list")
ap.add_argument("--list", action="store_true", help="list the shipped configs and exit")
ap.add_argument("--vx", type=float, default=0.3, help="forward, m/s")
ap.add_argument("--vy", type=float, default=0.0, help="left, m/s")
ap.add_argument("--wz", type=float, default=0.0, help="yaw rate, rad/s")
ap.add_argument("--seconds", type=float, default=4.0)
args = ap.parse_args()

configs = hiwbc.robot_configs()
if args.list:
    for name, path in configs.items():
        print(f"{name}: {header(path)}")
    raise SystemExit
if args.config not in configs:
    raise SystemExit(f"unknown config {args.config!r}; one of {sorted(configs)}")

robot = make_robot(args.config)
print("velocity limits (min, max) of vx, vy, wz:", robot.base_velocity_limits)
robot.connect()
try:
    start = np.asarray(robot.get_observation().base_position[:2]).copy()
    walk = Action(mode=ControlMode.BASE_VELOCITY,
                  base_velocity=np.array([args.vx, args.vy, args.wz]))
    for _ in range(round(args.seconds / float(robot.dt))):
        robot.send_action(walk)  # in simulation each send advances one control tick
    end = np.asarray(robot.get_observation().base_position[:2])
    print(f"moved {np.linalg.norm(end - start):.2f} m in {args.seconds:g} s")
    robot.hold()
finally:
    robot.disconnect()
