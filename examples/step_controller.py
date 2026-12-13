"""Step a controller without a robot or weights.

A controller is a pure step: (state, reference) -> joint target. Here a stub forward
function stands in for a checkpoint, so this runs with the core install only:

    python examples/step_controller.py
"""

import numpy as np

from hiwbc import ControllerState, Reference, ReferenceKind, make_controller

n = 12  # joints, in the policy's training order
ctrl = make_controller(
    "unitree_loco",
    num_actions=n,
    default_pos=np.zeros(n),
    forward_fn=lambda obs: np.zeros(n, dtype=np.float32),  # stands in for a checkpoint
)
state = ControllerState(
    dof_pos=np.zeros(n),
    dof_vel=np.zeros(n),
    base_quat=np.array([0.0, 0.0, 0.0, 1.0]),  # [x, y, z, w]
    base_ang_vel=np.zeros(3),
)
walk = Reference(kind=ReferenceKind.VELOCITY, value=np.array([0.5, 0.0, 0.0]))  # vx, vy, wz

for _ in range(50):  # 1 s at 50 Hz
    target = ctrl.step(state, walk)

print("PD position target:", target.position.shape, target.position.round(3))
