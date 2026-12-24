# lerobot-async-rby1

RB-Y1 robot client for policy servers outside LeRobot: openpi (Pi0.5) and NVIDIA GR00T
N1.6, over ZMQ. The client sends the latest observation, receives an action chunk and
merges it into the action queue while the robot keeps moving.

```bash
pip install -e lerobot-robot-rby1 -e lerobot-async-rby1
```

## Run

```bash
rby1-robot-client-demo \
  --robot.type=rby1 \
  --robot.address=192.168.30.1:50051 \
  --robot.cameras='{front: {...}, right: {...}, left: {...}}' \
  --server_address=<policy-host>:5556 \
  --task="<task description>"
```

| Command | Description |
|---------|-------------|
| `rby1-robot-client-demo` | Pi0.5 client with keys; waits for and reconnects to the server |
| `rby1-robot-client` | Plain client, `--backend=pi05_zmq` (default) or `--backend=groot_zmq` |

Keys of `rby1-robot-client-demo`:

| Key | Action |
|-----|--------|
| `s` | Pause, drop queued actions, open the grippers, move to the ready pose |
| `f` | Resume with a fresh observation |

| Option | Default | Description |
|--------|---------|-------------|
| `--chunk_size_threshold` | `0.5` | Send the next observation when the queue holds this share of a chunk or less |
| `--aggregate_fn_name` | `weighted_average` | How an overlapping new chunk is merged into the queue |
| `--fps` | `30` | Control loop rate |
| `--torso_impedance` (demo) | `false` | Hold the torso with joint impedance (`--robot.joint_impedance_torso_hold`) |
| `--ready_pose_min_time` (demo) | robot default | Duration (s) of the ready-pose motion on `s` |
| `--pause_gripper_open` (demo) | `1.0` | Gripper opening on `s` (1.0 = fully open) |

## Robot and server

The robot must have these 16 actions, in this order, and the cameras `front`, `right`
and `left` (the default `rby1` configuration):

```
right_arm_0.pos .. right_arm_6.pos, left_arm_0.pos .. left_arm_6.pos,
right_gripper_0.pos, left_gripper_0.pos
```

`pi05_zmq` sends `observation/front_image`, `observation/left_image`,
`observation/right_image`, `observation/state` (16 values, order above) and `prompt`,
and expects `actions` of shape `(T, >=16)`. `groot_zmq` sends the GR00T N1.6 `video`,
`state` and `language` maps and expects `right_arm`, `left_arm`, `right_gripper` and
`left_gripper` actions.
