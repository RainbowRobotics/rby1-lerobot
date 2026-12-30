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
| `rby1-robot-replay` | Sends the actions of a JSON lines file, without a server (`--actions_file=...`) |
| `rby1-act-policy-server` | Inference machine: serves a LeRobot ACT policy to `rby1-zmq-rollout` ([usage](../README.md#whole-body--ee-policies-over-zmq)) |

Keys of `rby1-robot-client-demo`:

| Key | Action |
|-----|--------|
| `s` | Pause, drop queued actions, open the grippers, move to the ready pose |
| `f` | Resume with a fresh observation |
| `a` / `b` | Use the instruction of `--task` / `--task_mirrored` from the next request on |
| `w` | Turn the left wrist by `--wrist_nudge_deg` (default 30, clockwise) while the policy keeps running |
| `r` | Switch the debug recording on / off |

| Option | Default | Description |
|--------|---------|-------------|
| `--chunk_size_threshold` | `0.5` | Request the next chunk when the queue holds this share of a chunk or less |
| `--aggregate_fn_name` | `weighted_average` | How an overlapping new chunk is merged into the queue |
| `--fps` | `30` | Control loop rate, one action per turn: `30` plays a 30 fps dataset's policy at its own speed, `60` at twice that |
| `--restart_blend_steps` | `10` | Steps over which a chunk that meets an empty queue takes over from the last action (`0` = at once) |
| `--torso_impedance` (demo) | `false` | Hold the torso with joint impedance (`--robot.joint_impedance_torso_hold`) |
| `--ready_pose_min_time` (demo) | robot default | Duration (s) of the ready-pose motion on `s` |
| `--pause_gripper_open` (demo) | `1.0` | Gripper opening on `s` (1.0 = fully open) |
| `--task_mirrored` (demo) | none | Second instruction, for key `b` |
| `--debug_record` (demo) | `false` | Record from the start (see below) |
| `--extra_latency_ms` (demo) | `0` | Hold every server reply this long before it is used, for latency tests |
| `--debug_visualize_queue_size` | `false` | Plot the action queue size when the client stops |

## Old commands

`python -m lerobot.async_inference.robot_client[_demo] ...`, written for lerobot 0.5.x / 0.6.x,
runs this client when [`lerobot-rby1-legacy`](../lerobot-rby1-legacy) is installed.

Every `python -m ...` command, also `python -m lerobot_async_inference...`, moves the robot as it
did with plugin 0.1.x. The `rby1-robot-*` commands use the plugin's current defaults instead.

| `--robot.` option | `python -m ...` | `rby1-robot-*` |
|---|---|---|
| `use_joint_impedance` | `true` | `false` |
| `joint_impedance_arm_stiffness` | 150 (`arm_6`: 70) | 1075 … 148 |
| `joint_impedance_arm_torque_limit` | 40 | 30 … 4 |
| `joint_impedance_torso_torque_limit`, `joint_impedance_torso_damping_ratio` (torso hold) | 500, 0.7 | 270 … 120, 1.0 |
| `unlimited_mode` | `true` | EE mode only |
| `joint_startup_ramp_after_ready_pose` | `false` | `true` |
| `gripper_position_torque` | 0.3 | 0.46 |

`--ready_pose_min_time` of the demo client is 1.5 s there. Change any of these on the command line
or, for one robot, in the `legacy_client` section of its
[`robot.yaml`](../README.md#settings-of-one-robot-robotyaml).

## Debug recording

With `--debug_record=true`, or after `r`, the demo client writes what it sent to the server,
what came back, what it commanded and the robot state (100 Hz) to
`~/infer_records/<YYYYmmdd_HHMMSS>/` (`--debug_record_dir`). The images stop below 2 GB of
free disk space (`--debug_record_min_free_gb`) and the recording below half of that.

```bash
python -m lerobot_async_inference.inspect_infer_record ~/infer_records/<session> [--video]
```

writes `summary.md` and plots into the session folder.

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
