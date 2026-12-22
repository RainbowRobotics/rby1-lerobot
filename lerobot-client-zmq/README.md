# LeRobot ZMQ Client

Asynchronous ZMQ inference client for LeRobot 0.7.x.

This project supports remote policy inference with RB-Y1 robots using Pi0.5, GR00T N1.6, and extensible policy adapters.

## Requirements

Tested development environment:

- Python 3.12
- LeRobot 0.7.1
- lerobot-robot-rby1 0.3.1
- PyTorch
- NumPy
- PyZMQ
- MsgPack

The RB-Y1 robot plugin must be installed separately.

## Installation

Use an existing LeRobot environment.

```bash
git clone https://github.com/ssongzoe/lerobot_client_zmq.git
cd lerobot_client_zmq

uv pip install -e . --no-deps
```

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

The rollout requires the robot's configured cameras and grippers to be available.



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
| `chunk_size_threshold` | `0.5` |
| `aggregate_fn_name` | `weighted_average` |
| `guard_steps` | `5` |
| `interpolation_multiplier` | `1` |
| `return_to_initial_position` | `false` |

Initial-position return is not supported when using dataset metadata.

### Action Chunk Aggregation

The client uses timestep-based action chunk aggregation.

| Method | Description |
|---|---|
| `weighted_average` | 0.3 × old + 0.7 × new |
| `latest_only` | New action only |
| `average` | 0.5 × old + 0.5 × new |
| `conservative` | 0.7 × old + 0.3 × new |

Default aggregation:

```python
action = 0.3 * old_action + 0.7 * new_action
```