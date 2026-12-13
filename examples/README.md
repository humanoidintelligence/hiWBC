# Examples

English | [简体中文](./README.zh-CN.md)

Short programs and robot configs to copy from. They are in the source tree and the
sdist, not in the installed package. Run them from the repository root after
`pip install -e .`. The robot configs hiWBC ships are listed by
`hiwbc.robot_configs()` and opened by name (`make_robot("g1_sonic")`); the examples
refer to them by name.

| Example | What it does | Needs |
|---|---|---|
| [`step_controller.py`](step_controller.py) | Steps `unitree_loco` with a stub forward function: no robot, no weights | the core install |
| [`g1_sonic_walk.py`](g1_sonic_walk.py) | SONIC on the simulated G1: walks forward, then back to the start with `BASE_POSE` | hiRobot `sim` extra, `onnx` extra, `python -m hiwbc.setup g1_sonic` |
| [`sim_walk.py`](sim_walk.py) | Walks any shipped config on a velocity command (`--list` shows them) | that config's extras and files (`python -m hiwbc.setup <config>`) |
| [`g1_sonic_remote.yaml`](g1_sonic_remote.yaml) | `g1_sonic` with the model forward on a `python -m hiwbc.serve` server | a server with the SONIC checkpoints |
| [`g1_blinkmimic.yaml`](g1_blinkmimic.yaml) | Your BlinkMimic checkpoint playing `MOTION_CLIP`s on the standing G1 | `torch` extra, a policy you trained |

## Setup

```bash
pip install -e '.[onnx]'           # hiRobot first if pip cannot find it, with its sim extra
hirobot assets fetch unitree_g1    # the G1 MJCF (unitree_ros)
python -m hiwbc.setup g1_sonic     # SONIC checkpoints into ~/.cache/hiwbc/sonic; --check only reports
```

```bash
python examples/step_controller.py
python examples/g1_sonic_walk.py
python examples/sim_walk.py --list
python examples/sim_walk.py --config g1_unitree_loco --vx 0.5
```

## Remote inference

`g1_sonic_remote.yaml` keeps the control loop on the robot and calls the model on
a server. On the server (it needs the same checkpoints):

```bash
python -m hiwbc.serve --profile sonic/unitree_g1 --host 0.0.0.0 --port 5555
```

Set `endpoint` in the YAML to the server's address (hiRobot does not expand
environment variables in configs), then `make_robot("examples/g1_sonic_remote.yaml")`.
The service has no authentication; use it only on a trusted wired network
([robot guide §8](../docs/guides/robot.md#8-remote-inference)).

## BlinkMimic

`g1_blinkmimic.yaml` loads `~/.cache/hiwbc/blinkmimic/policy.pt`; set `checkpoint`
to your policy. Send it clips as in the
[motion tracking guide](../docs/guides/motion_tracking.md#blinkmimic).
