"""SONIC on the simulated G1: walk forward, then walk back to the start with BASE_POSE.

Needs hiRobot's ``sim`` extra, hiWBC's ``onnx`` extra and the SONIC checkpoints:

    pip install -e '.[onnx]'                 # and hiRobot with its sim extra
    hirobot assets fetch unitree_g1          # the G1 MJCF
    python -m hiwbc.setup g1_sonic           # the SONIC checkpoints, under ~/.cache/hiwbc/sonic
    python examples/g1_sonic_walk.py

In MuJoCo the G1 walks about 1.5 m forward and comes back to within the config's
``pos_tol`` (0.15 m) of the start. ``g1_sonic`` is the robot config hiWBC ships
(``hiwbc.robot_configs()``).
"""

import numpy as np
from hirobot import Action, ControlMode, make_robot

robot = make_robot("g1_sonic")
print("modes:", [m.name for m in robot.action_modes])
robot.connect()
try:
    start = np.asarray(robot.get_observation().base_position[:2]).copy()

    walk = Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.array([0.4, 0.0, 0.0]))
    for _ in range(250):  # 5 s at 50 Hz; in simulation each send advances one tick
        robot.send_action(walk)
    far = np.asarray(robot.get_observation().base_position[:2])
    print(f"walked {np.linalg.norm(far - start):.2f} m")

    home = Action(mode=ControlMode.BASE_POSE, base_target=np.array([*start, 0.0]))  # x, y, yaw
    for _ in range(1500):  # at most 30 s
        if robot.get_status().command.done:
            break
        robot.send_action(home)  # the same object each step: keep walking to the goal
    back = np.asarray(robot.get_observation().base_position[:2])
    print(f"back within {np.linalg.norm(back - start):.2f} m of the start")

    robot.hold()  # stand still
finally:
    robot.disconnect()
