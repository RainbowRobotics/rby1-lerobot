# LeRobot ZMQ Client

Asynchronous ZMQ inference client for LeRobot 0.7.x.

This project supports remote policy inference with RB-Y1 robots using Pi0.5, GR00T N1.6, and extensible policy adapters.

## Requirements

Tested development environment:

- Python 3.12
- LeRobot 0.7.1
- lerobot-robot-rby1 0.4.0 (this repository)
- PyTorch
- NumPy
- PyZMQ
- MsgPack


## Installation

In the root of this repository, in an existing LeRobot environment:

```bash
pip install -e lerobot-robot-rby1 -e lerobot-client-zmq
```

This client was developed in https://github.com/ssongzoe/lerobot_client_zmq; its history is
part of this repository.

## Supported Policies

| Policy | Backend | 
|---|---|
| Pi0.5 | `pi05` | 
| GR00T N1.6 | `groot_n16` | 

## Rollout

### Pi0.5

```bash
python -m lerobot_client_zmq.rollout \
  --robot.type=rby1 \
  --robot.address=192.168.30.1:50051 \
  --robot.model=m \
  --robot.version=1.2 \
  --backend=pi05 \
  --server_address=192.168.0.3:5566 \
  --task="Sort the flowers by color."
```

### GR00T N1.6

```bash
python -m lerobot_client_zmq.rollout \
  --robot.type=rby1 \
  --robot.address=192.168.30.1:50051 \
  --robot.model=m \
  --robot.version=1.2 \
  --backend=groot_n16 \
  --server_address=192.168.0.3:5566 \
  --task="Sort the flowers by color."
```

### Pi0.5, whole body

```bash
cd lerobot-client-zmq
python -m lerobot_client_zmq.rollout \
  --robot.type=rby1 \
  --robot.address=192.168.30.1:50051 \
  --robot.action_mode=wholebody \
  --robot.use_torso=true \
  --robot.use_head=true \
  --robot.use_mobile_base=true \
  --robot.theta_vel_unit=rad/s \
  --meta_path=examples/bobbin_info.json \
  --server_address=192.168.0.3:5566 \
  --aggregate_fn_name=weighted_average
```

`--meta_path` is described in [Dataset Metadata](#optional-dataset-metadata). The metadata has
no units: `--robot.theta_vel_unit` must be the unit of the dataset's `theta.vel`, which is
`rad/s` for datasets recorded with plugin 0.3.x or the former whole-body branch.

The rollout requires the robot's configured cameras and grippers to be available.

## Interactive Pause / Resume

Run the same rollout command in an interactive Linux terminal (including SSH with a TTY).

- `s`: discard pending policy actions, cancel the local outstanding inference request,
  clear the interpolator, stop a moving mobile base, and call the robot driver's
  `move_to_ready_pose()` with its default timing.
- `f`: resume from a fresh observation after the ready-pose call succeeds.
  Keys typed during the ready-pose call are processed after it returns.
- `Ctrl+C`: exit as before.

No additional gripper-open command is issued. The driver's ready-pose behavior
still applies. Ensure the robot's path to ready pose is clear and any held
object is safe before pressing `s`. This is an operator control, not an
emergency stop. If the ready-pose call fails, the client remains paused;
press `s` to retry. Noninteractive runs retain the existing behavior.

Supported for both policy adapters when the robot driver provides
`move_to_ready_pose()`, including Pi0.5 metadata mode. No changes to the
policy server are needed. An abandoned request may still be computing on the
server, so the first resumed response can be delayed.


## Optional: Dataset Metadata

For users who wish to use a different observation or action configuration, the Pi0.5 backend optionally supports metadata-driven feature mapping using the LeRobot dataset's `meta/info.json`.

The metadata provides:

- Observation state dimension and ordered feature names
- Action dimension and ordered feature names
- Camera information
- Dataset FPS

Only the metadata file is required, not the full training dataset.

Download the metadata file from Hugging Face:

```bash
hf download YOUR_DATASET_REPO_ID meta/info.json \
  --repo-type dataset \
  --local-dir ./metadata
```

Add the following option to the rollout command:

```bash
--meta_path=./metadata/meta/info.json
```

**Notes:**

- This feature is optional and currently available only for Pi0.5.
- Without `meta_path`, the default 16D dual-arm joint and gripper configuration is used.
- The metadata must match the served policy and robot configuration.



## Control Configuration

Default settings:

| Parameter | Default |
|---|---|
| `fps` | `30` |
| `chunk_size_threshold` | `0.8` |
| `aggregate_fn_name` | `weighted_average` |
| `guard_steps` | `4` |
| `interpolation_multiplier` | `1` |
| `return_to_initial_position` | `false` |

Initial-position return is not supported when using dataset metadata.

### Control Rate

The control loop only sends actions, at `fps`. A separate thread reads the observation when a chunk
is due (the queue is down to `chunk_size_threshold` of a chunk), right before it asks the policy
server, so neither the cameras nor a slow answer hold back the control loop.

The answer has to come before the queue is empty: with a chunk of 40 actions, reading and answering
together may take about 660 ms at `fps` 30 and 330 ms at 60 (half a chunk). Later than that, the
robot holds its last pose until the answer arrives.

### Action Chunk Aggregation

The client uses timestep-based action chunk aggregation.

| Method | Description |
|---|---|
| `weighted_average` | 0.2 × old + 0.8 × new |
| `latest_only` | New action only |
| `average` | 0.5 × old + 0.5 × new |
| `conservative` | 0.7 × old + 0.3 × new |

Default aggregation:

```python
action = 0.2 * old_action + 0.8 * new_action
```

End-effector orientations (`.wx`, `.wy`, `.wz`) are averaged as orientations: near 180 degrees the
same orientation can be written with either sign, and the new one takes the sign closest to the old.
