# RB-Y1

[Rainbow Robotics RB-Y1](https://rainbow-robotics.com/en/products/rb-y1/) is a bimanual robot designed for physical AI research. This repository provides a LeRobot plugin for controlling RB-Y1 with a leader arm teleoperation setup, enabling intuitive data collection and experimentation.

## Overview
<img width="1599" height="905" alt="Image" src="https://github.com/user-attachments/assets/bbea002e-b8b5-4a8b-8aae-a5fb38f830f0" />

## Platform Requirements
- **RB-Y1**: Currently, **only robots version 1.2 or lower are supported.** Support for version 1.3 is coming soon.
- **Linux**: Tested on Ubuntu 22.04 (x86-64 and ARM64).
- **Python 3.12+** and **LeRobot 0.7.1** (see [Compatibility](#compatibility)).
- **Ethernet connection to RPC**: Ethernet connection to the RPC at `192.168.30.1` (or desired IP).
- **Teleoperation device**: Leader arm connected to the RB-Y1 UPC via a 4-pin MOCO cable, or a Meta Quest headset ([whole-body VR](#whole-body-vr-teleoperation-meta-quest-body--hand-tracking)).

## ⚠️Safety Guide

Before operating RB-Y1, please read the official safety documentation provided
by Rainbow Robotics. Key points:

- **Clear workspace**: Keep the robot's full range of motion free of people and
  obstacles before powering on.
- **Secure the robot**: Secure the base to a stable surface before
  operation.
- **Payload limits**: Do not exceed specified payload(3kg) limits for the arms.
- **Emergency stop**: Know the location and operation of the hardware
  emergency-stop switch.
- **Leader arm posture**: Place the leader arm in a safe posture before running
  `connect()` — the arm will execute a smooth trajectory to the ready pose.

## Hardware Setup

### RB-Y1(Follower Robot)

1. Power on RPC, UPC and verify it boots normally.
2. Verify connectivity at UPC:
   ```bash
   ping 192.168.30.1
   ```

### Leader Arm

1. Connect the leader arm to the RB-Y1(UPC) via 4-Pin MOCO cable.
2. Verify connectivity at UPC:
   ```bash
   ls /dev/rb*
   # should show `/dev/rby1_leader_arm` or `/dev/rby1_master_arm` for the leader arm
   # This command verifies that the RS485 communication module is connected, but it does not confirm that the actual reader arm is connected.
   ```

## Install LeRobot 🤗

In a Python 3.12 environment of its own
([LeRobot Installation Guide](https://huggingface.co/docs/lerobot/installation), up to `conda activate`):

```bash
conda activate lerobot
git clone https://github.com/rainbowrobotics/rby1-lerobot.git
cd rby1-lerobot
make install                  # LeRobot 0.7.1, the RB-Y1 SDK, all packages of this repository, pyrealsense2
make install WITH=spacemouse  # also the SpaceMouse plugin
```

Run it again after a `git pull`. It works the same on a PC and on the robot's UPC, also on top
of an environment with an older version of the plugins:

- An installed package that satisfies the requirements stays as it is, e.g. torch 2.10 or newer.
  Without an NVIDIA GPU, and on the UPC, a missing or older torch is replaced by the CPU build.
  (LeRobot 0.7.1 itself accepts torch 2.7, but its `lerobot-record` and `lerobot-rollout` do not
  start before 2.10.)
- The packages of before are saved in `~/.cache/rby1_lerobot/`; the first line of the output has the
  command that installs them again.
- `make install DRY_RUN=1` only shows what would change.
- It stops when programs are running with this environment, e.g. a robot client
  (`FORCE=1` installs anyway).

To try a version next to an environment that others use, put a small one on top of it. It only
holds what differs, and the environment below does not change:

```bash
~/miniforge3/envs/lerobot/bin/python -m venv --system-site-packages ~/venvs/rby1-trial
source ~/venvs/rby1-trial/bin/activate && make install
```

`make doctor` shows what is installed: versions, whether the packages come from this copy of the
repository, broken requirements, leftovers of deleted copies, whether the commands start, and the
[`robot.yaml`](#settings-of-one-robot-robotyaml) of this computer.

The SpaceMouse plugin is developed in
[its own repository](https://github.com/JeonSangMin-sw2/rby1_3d_mouse_teleop). `components.toml` names the
commit that was tested with this version. `make bump-spacemouse REF=<commit or tag>` changes it,
and `make dev-spacemouse` installs an editable copy in `third_party/`.

<details>
<summary>Step by step, without make</summary>

```bash
# 0. Install the LeRobot CLI dependencies
#    From PyPI:
pip install 'lerobot[core_scripts]==0.7.1'
#    or, inside a LeRobot source checkout (tag v0.7.1):
#    pip install -e ".[core_scripts]"
#    Add the `training` extra (e.g. 'lerobot[core_scripts,training]') to train
#    policies with lerobot-train on the same machine.
#    lerobot-train logs each run with Trackio, synced to the private Hub Space
#    <user>/lerobot-trackio when you are logged in; --trackio.push_to_hub=false keeps
#    runs local, --trackio.enable=false turns logging off.
#    LeRobot 0.7.1 installs CUDA 13 torch wheels on Linux (NVIDIA driver >= 580.65).
#    On a machine without a GPU (e.g. the UPC) install CPU torch first, or with uv:
#    UV_TORCH_BACKEND=cpu uv pip install 'lerobot[core_scripts]==0.7.1'

# 1. Create a working directory and move into it
#    (to avoid accidentally cloning inside the LeRobot package folder)
mkdir -p ~/rby1-lerobot && cd ~

# 2. Install the RB-Y1 SDK
pip install rby1-sdk

# 3. Clone this repository
git clone https://github.com/rainbowrobotics/rby1-lerobot.git
cd rby1-lerobot

# 4. Install the RB-Y1 robot, teleoperator plugins and dependencies
pip install -e lerobot-robot-rby1
pip install -e lerobot-teleoperator-rby1
#    Robot clients for policy servers (optional)
pip install -e lerobot-async-rby1 -e lerobot-client-zmq -e lerobot-rby1-legacy

# 5. (only for Intel RealSense cameras) Install pyrealsense2
#    x86-64:
pip install 'lerobot[intelrealsense]==0.7.1'
#    RB-Y1's UPC (ARM64): the official pyrealsense2 package on PyPI does not
#    support ARM64, so a pre-built wheel (ARM64, Python 3.12) is included here.
pip install pyrealsense2-2.56.5-cp312-cp312-linux_aarch64.whl
```

</details>

The leader arm needs the SDK's URDF of the attached leader arm. There are two:
`leader_arm` (original wrist) and `leader_arm_ypr` (YPR wrist, shipped with every v1.3
and v1.4 robot, whatever the model). By default (`--teleop.leader_arm_model=auto`)
`connect()` asks the robot at `--teleop.robot_address` for its model and version and picks
the matching one; pass
`--teleop.leader_arm_model=leader_arm` or `leader_arm_ypr` to choose it yourself (e.g. a
swapped leader arm). `leader_arm_ypr` needs an `rby1-sdk` that ships this model (the
release that adds `rby1_sdk.upc.select_leader_arm_model`). With an older SDK, `connect()`
refuses an explicit `leader_arm_ypr`, and also `auto` on a robot that ships with it (a
v1.3/v1.4 robot), before anything is powered: upgrade `rby1-sdk`, or pass
`--teleop.leader_arm_model=leader_arm` if that robot really has the original leader arm.
Other robots stay on `leader_arm` as before. The URDF is looked up in `--teleop.leader_arm_models_dir`, the installed
`rby1-sdk`, an `rby1-sdk` source checkout and `~/rby1-sdk/models`; if `connect()` reports
that it cannot find it, pass `--teleop.leader_arm_models_dir=<rby1-sdk checkout>/models`
or the file itself with `--teleop.leader_arm_model_path` (or `RBY1_LEADER_ARM_MODEL`).
Earlier releases told everyone to set that path to `leader_arm`: on a v1.3/v1.4 robot
remove it so that `auto` can pick `leader_arm_ypr` (`connect()` warns when it is still set).

With the YPR wrist leader arm, set `--teleop.version=1.3` (also on a v1.4 robot): the
v1.2 init pose puts `J5_Wrist_Pitch_R` / `J12_Wrist_Pitch_L` at −65°, past the YPR wrist's
±50°, and `connect()` refuses it before the 12 V supply is switched on.

## Cameras (Optional)


> **Note**: Camera bracket accessories are available for purchase. Example photos of camera mounting configurations are below.
<img width="360" height="480" alt="Image" src="https://github.com/user-attachments/assets/e5fb529b-80c6-45f6-b950-dca57087bf3c" />
<img width="360" height="480" alt="Image" src="https://github.com/user-attachments/assets/b92c4f1f-e2ee-4ce9-b9b6-e77e49c88a99" />

Mount the Intel RealSense cameras and record their serial numbers for the configuration step.
You can verify the serial numbers using the following command:
```bash
lerobot-find-cameras realsense # or opencv
```
Alternatively, you can mount and use any camera of your choice. Please refer to the link below for instructions on how to connect cameras, including OpenCV:

[LeRobot Camera Guide](https://huggingface.co/docs/lerobot/cameras)


## Teleoperate

### Without Camera

```bash
lerobot-teleoperate \
  --robot.type=rby1 \
  --robot.address=192.168.30.1:50051 \
  --teleop.type=rby1_leader_arm
```

The follower robot mirrors the leader arm's joint positions in real time. No
calibration is required — absolute encoders ensure the arms are in sync as soon
as both units reach the ready pose.

### With Camera

Add one or more cameras by passing a `cameras` configuration:

```bash
lerobot-teleoperate \
  --robot.type=rby1 \
  --robot.address=192.168.30.1:50051 \
  --robot.cameras='{"front": {"type": "intelrealsense", "serial_number_or_name": "XXXXXXXXX", "fps": 30, "width": 640, "height": 480}}' \
  --teleop.type=rby1_leader_arm \
  --display_data=true
```

Replace `XXXXXXXXX` with your RealSense serial number. You can add `right` and
`left` cameras using the same pattern.

### One arm, or an arm without a gripper

Turn an arm off on both sides; its gripper is then not used either, so it may be
missing or unpowered (connect neither powers its tool flange nor homes it):

```bash
lerobot-record \
  --robot.type=rby1 --robot.address=192.168.30.1:50051 \
  --robot.use_right_arm=false \
  --teleop.type=rby1_leader_arm --teleop.use_right_arm=false \
  ...
```

The observation and action then hold the left arm and its gripper only
(`left_arm_0..6.pos`, `left_gripper_0.pos`). For an arm without a gripper, keep
the arm and set `use_<side>_gripper=false` on the robot and the teleoperator.

### Mobile base (keyboard or gamepad)

On a robot with a mobile base, set `--robot.use_mobile_base=true` and drive the base
with LeRobot's composite teleoperator: a keyboard or gamepad for the base, and
optionally the leader arm for the arms. Joints that no device commands hold the
position they had when the session started.

```bash
lerobot-teleoperate \
  --robot.type=rby1 \
  --robot.address=192.168.30.1:50051 \
  --robot.use_mobile_base=true \
  --teleop.type=composite \
  --teleop.base.type=keyboard \
  --teleop.arm.type=rby1_leader_arm \
  --teleop.arm.robot_address=192.168.30.1:50051
```

- Keys: W / S forward and back, A / D left and right, Z / X turn left and right,
  `+` / `-` speed preset (0.1 / 0.2 / 0.3 m/s and 30 / 60 / 90 deg/s by default; change them with
  `--teleop.mapping.linear_speeds='[0.05,0.1,0.2]' --teleop.mapping.angular_speeds='[15,30,45]'`).
- The keyboard needs a desktop session (X11). On a headless UPC use a gamepad
  (`pip install 'lerobot[gamepad]'`): `--teleop.base.type=gamepad --teleop.base.use_gripper=false`,
  maximum speeds with `--teleop.mapping.type=gamepad --teleop.mapping.linear_speed=0.3
  --teleop.mapping.angular_speed=40`.
- Omit `--teleop.arm.*` to drive only the base. The same flags work with `lerobot-record`.
- Base actions follow the LeRobot convention: `x.vel` / `y.vel` in m/s (body frame, x forward,
  y left) and `theta.vel` in deg/s, counter-clockwise positive (keep the default
  `--robot.theta_vel_unit=deg/s`: LeRobot's keyboard / gamepad mapping always sends deg/s).
  The robot clamps them to
  `mobile_base_max_linear_velocity` (m/s) and `mobile_base_max_angular_velocity` (rad/s, so
  the default 1.4 is about 80 deg/s), and stops the base `mobile_base_hold_time` after the
  actions stop.

## Record Data and upload to HF

```bash
lerobot-record \
  --robot.type=rby1 \
  --robot.address=192.168.30.1:50051 \
  --teleop.type=rby1_leader_arm \
  --dataset.repo_id=<hf_username>/<dataset_name> \
  --dataset.single_task="<task description>" \
  --dataset.num_episodes=50 \
  --dataset.fps=30
```

## Record Data without uploading

Whole-body VR teleoperation, local dataset only. Between episodes the robot opens its
grippers, returns to the ready pose and waits (`ready_on_record_reset`); control starts
again together with the next episode.

```bash
lerobot-record \
  --robot.type=rby1 \
  --robot.address=192.168.30.1:50051 \
  --robot.action_mode=wholebody \
  --robot.use_torso=true --robot.use_head=true --robot.use_mobile_base=true \
  --robot.mobile_base_max_linear_velocity=0.8 --robot.mobile_base_max_angular_velocity=1.5 \
  --robot.mobile_base_linear_acceleration_limit=2.0 --robot.mobile_base_angular_acceleration_limit=4.0 \
  --robot.ready_body_deg='[0,45,-80,45,0,0, 0,-15,0,-120,0,30,0, 0,15,0,-120,0,30,0]' \
  --robot.ready_head_deg='[0,30]' \
  --robot.gripper_max_open=0.5 \
  --robot.ready_on_record_reset=true \
  --teleop.type=rby1_vr_wholebody \
  --teleop.robot_address=192.168.30.1:50051 \
  --teleop.headset_ip=192.168.0.111 \
  --dataset.repo_id=local/wb_test \
  --dataset.root=/home/nvidia/datasets/wb_1118_test \
  --dataset.push_to_hub=false \
  --dataset.single_task="pick up the bobin and put in the rag" \
  --dataset.num_episodes=50 \
  --dataset.episode_time_s=3000 \
  --dataset.reset_time_s=3000 \
  --dataset.fps=30
```

## Whole-body VR Teleoperation (Meta Quest body + hand tracking)

`--teleop.type=rby1_vr_wholebody` drives the torso, both arms, the head, the
grippers and the mobile base from the operator's body — no controllers. The Quest
runs the Meta_with_hands app (inside-out body tracking + hand tracking, TCP NDJSON
on port 5555); the follower runs `action_mode="wholebody"`, where torso and arms are
resolved by **one** Cartesian impedance solver whose arm nullspace targets come from
the teleoperator's analytic IK (that is what places the elbow).

| Operator | Robot |
|----------|-------|
| Palm position / hand orientation | `link_<side>_arm_6` pose (elbow flexion mapped 1:1 to the robot elbow, `hand_map="elbow"`) |
| Elbow direction | Nullspace targets for the three shoulder joints (`<side>_arm_0..2.null`); they pin the elbow swivel |
| Upper-body tilt / twist | `link_torso_5` orientation (clamped) |
| Walking / turning (pelvis) | Base velocity, closed loop on the base odometry. The base moves `base_scale` (0.6) × your displacement and turns `base_scale_yaw` (0.6) × your turn; the rest of the turn goes to the torso yaw |
| — (`head_mode="gaze"`, default) | `head_0` / `head_1` look at a robot hand tip: the left one after each latch, **p** switches hands |
| Gaze (HMD) (`head_mode="hmd"`) | `head_0` / `head_1` |
| Thumb–index pinch | Gripper close |

With head, grippers and base enabled the action is **31-D** (18 EE pose + 6 nullspace
+ 2 head + 2 gripper + 3 base velocity) and the state **24-D** (20 body joints + 2 head
+ 2 gripper; no EE poses), so both fit policies limited to 32 dimensions (PI0.5).

The bundled arm model is RB-Y1 **M v1.3**; `connect()` compares it with the robot's
FK and fails on a mismatch (`--teleop.ignore_model_check=true` to override).

```bash
lerobot-teleoperate \
  --robot.type=rby1 \
  --robot.address=192.168.30.1:50051 \
  --robot.action_mode=wholebody \
  --robot.use_torso=true --robot.use_head=true --robot.use_mobile_base=true \
  --robot.mobile_base_max_linear_velocity=0.8 --robot.mobile_base_max_angular_velocity=1.5 \
  --robot.mobile_base_linear_acceleration_limit=2.0 --robot.mobile_base_angular_acceleration_limit=4.0 \
  --robot.ready_body_deg='[0,45,-80,45,0,0, 0,-15,0,-120,0,30,0, 0,15,0,-120,0,30,0]' \
  --robot.ready_head_deg='[0,30]' \
  --teleop.type=rby1_vr_wholebody \
  --teleop.robot_address=192.168.30.1:50051 \
  --teleop.headset_ip=<quest-ip> \
  --fps=50
```

1. The robot moves to the ready pose above (the pose the retargeting is tuned for).
2. Stand in a similar posture and press **Enter** in that terminal: this instant is
   Δ = 0 between you and the robot. **Space** holds (base stops, arms and torso keep
   their target); **Enter** re-latches and resumes; **p** switches the hand the head
   looks at. The torso yaw clamps at ±120°, so after turning more than about ±300°
   since the latch (with `base_scale_yaw=0.6`), press **Enter** to re-latch.

With `lerobot-record` and `--robot.ready_on_record_reset=true`, the end of an episode
(the start of the reset phase) opens the grippers, moves the robot to the ready pose
once — the same blocking joint-position motion as on connect, about 5 s — and leaves it
idle (control manager enabled, no command streamed, teleoperation ignored) until the
next episode. The base stops and does not drive back. The motion is a straight line in
joint space, so retract the arms before ending an episode. When the next episode starts
recording, the teleoperator latches by itself on the first frame
(`--teleop.record_auto_latch`, default `true`): stand in the robot's posture **before**
pressing → / `n`, because the hands are mapped absolutely and any difference is closed
within 0.5 s. If the body is not tracked at that moment, the loop waits (nothing is
recorded) until it is.

`use_head`, `use_gripper` (with `use_<side>_gripper`) and `use_mobile_base` must match
between `--robot.*` and `--teleop.*` (the teleoperator defaults them to `true`). Datasets
recorded with the former whole-body branch hold `theta.vel` in rad/s: to add episodes to
one, or to run its policy, set `--robot.theta_vel_unit=rad/s`; the teleoperator follows. The same flags work
with `lerobot-record`. Tuning fields (filters, slew, base gains, pinch thresholds)
are listed with their defaults in
[`config_rby1_vr_wholebody.py`](lerobot-teleoperator-rby1/lerobot_teleoperator_rby1/config_rby1_vr_wholebody.py).


## Configuration Options

### Robot (`Rby1Config`)

Pass any field as `--robot.<field>=<value>`. The fields are grouped by the RB-Y1
controller they feed; a group that is not active is ignored. All fields and their
comments are in [`config_rby1.py`](lerobot-robot-rby1/lerobot_robot_rby1/config_rby1.py).

#### Settings of one robot (`robot.yaml`)

Cameras, ready pose and gains that belong to one robot go into
`~/.config/rby1_lerobot/robot.yaml` on its computer, not into the code. They become the
defaults of every command there; an option on the command line always wins. The keys are the
option names, and `RBY1_ROBOT_CONFIG=<file>` selects another file. The leader arm starts from the
same `ready_body_deg`. A robot type built on `rby1`,
like `rby1_ft` of the SpaceMouse plugin, keeps its own value of an option that it redefines.

```yaml
robot:
  cameras:
    front: {type: intelrealsense, serial_number_or_name: "<serial>", fps: 30, width: 640, height: 480}
    right: {type: intelrealsense, serial_number_or_name: "<serial>", fps: 30, width: 480, height: 640, rotation: 90}
  ready_head_deg: [0, 49]
  use_joint_impedance: true
legacy_client:   # optional: on top of "robot", only for the old policy-client commands
  joint_impedance_right_arm_stiffness: [150, 150, 150, 150, 150, 150, 40]
```

The log of `connect()` names the options that came from the file, and the robot profile
records their values. The old policy-client commands are described in
[`lerobot-async-rby1/`](lerobot-async-rby1#old-commands).

**Connection**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `address` | `"192.168.30.1:50051"` | gRPC address of the robot |
| `model` | `"auto"` | Model variant: `"m"`, `"a"`, or `"auto"` to detect (`"ub"` is not supported) |
| `version` | `"auto"` | Robot version: `"1.0"`–`"1.3"`, or `"auto"` to detect |
| `connect_timeout_sec` | `3.0` | Timeout of the model / version detection |
| `move_to_ready_on_connect` | `True` | Move to the ready pose on `connect()` |
| `ready_pose_enabled_arms_only` | `False` | A disabled arm (`use_<side>_arm=False`) stays where it is during ready pose motions; by default both arms move |
| `ready_body_deg` / `ready_head_deg` | `None` | Ready pose in degrees: torso 6, right arm 7, left arm 7 / head 2. `None`: the pose of the robot's version |
| `unlimited_mode` | `None` | Enable the control manager even with a joint outside its limits. `None`: in EE and whole-body mode only |

**Features** — what the observation and the action contain

| Parameter | Default | Description |
|-----------|---------|-------------|
| `action_mode` | `"joint"` | `"joint"`: joint positions. `"ee"`: end-effector poses (e.g. from `rby1_vr`). `"wholebody"`: EE poses + arm nullspace targets + head, one solver (from `rby1_vr_wholebody`; needs `use_torso`, both arms) |
| `use_head` | `False` | `action_mode="wholebody"` only: head joints in observation / action |
| `use_right_arm` | `True` | Include the right arm in observation / action |
| `use_left_arm` | `True` | Include the left arm in observation / action |
| `use_torso` | `False` | Include the torso in observation / action (commanded in both action modes) |
| `use_gripper` | `True` | Enable RB-Y1 grippers |
| `use_right_gripper` / `use_left_gripper` | `True` | Per-side gripper switch (with `use_gripper=True`). A gripper is used only if its arm (`use_<side>_arm`) and its switch are on; one not in use is not powered, pinged, homed, read or commanded, so its hardware may be absent, and its `<side>_gripper_0.pos` key is not in the observation / action. Set the teleoperator's flags of the same name to match |
| `ready_on_record_reset` / `record_reset_gripper_wait` | `False` / `0.5` | `lerobot-record`: at the end of each episode open the grippers, wait this long (s), move to the ready pose once and stay idle until the next episode starts recording |
| `gripper_max_open` | `1.0` | How far the grippers open, as a fraction of the mechanical range (`0.5` = half). Gripper value 1.0 then means this limited opening; homing still opens fully once |
| `gripper_position_torque` | `0.46` | Largest torque (Nm) with which the grippers follow their target: how firmly they hold an object |
| `use_mobile_base` | `False` | Enable base control (Model M/A) |
| `theta_vel_unit` | `deg/s` | Unit of the `theta.vel` action, sent and recorded. `rad/s` is for datasets and policies made with 0.3.x or the whole-body branch. `rby1_vr` and `rby1_vr_wholebody` follow this option; LeRobot's keyboard / gamepad base teleop always sends deg/s |
| `use_velocity` | `False` | Add `.vel` channels to observations |
| `use_torque` | `False` | Add `.torque` channels to observations |
| `use_ft_sensor` | `False` | Add the raw wrist force / torque readings of each enabled arm to observations |
| `cameras` | `{}` | Dict of camera name → `CameraConfig` |

**Joint mode** (`action_mode="joint"`) — JointPosition / JointImpedance commands

| Parameter | Default | Description |
|-----------|---------|-------------|
| `joint_min_time` | `0.07` | `minimum_time` (s) of each command. Also used for the base velocity command |
| `joint_startup_min_time` | `5.0` | `minimum_time` (s) of the first command; ramps down to `joint_min_time` |
| `joint_startup_ramp_duration` | `5.0` | Length (s) of that ramp; `0` disables it |
| `joint_startup_ramp_after_ready_pose` | `True` | Ramp again after every ready-pose motion, not only after `connect()` |
| `joint_acceleration_limit_scale` | `30.0` | Multiplies the URDF acceleration limits |
| `joint_position_cutoff_frequency` | `5.0` | Low-pass cutoff (Hz) of JointPosition commands, set on the robot for the session |
| `use_joint_impedance` | `False` | Send JointImpedance instead of JointPosition commands |
| `joint_impedance_arm_stiffness` | `[1075, 990, 580, 265, 190, 205, 148]` | Arm stiffness (Nm/rad, `arm_0..6`), used for both arms. Larger towards the base, following the inertia each joint moves |
| `joint_impedance_right_arm_stiffness` / `joint_impedance_left_arm_stiffness` | `None` | Stiffness of one arm, if it differs from `joint_impedance_arm_stiffness` |
| `joint_impedance_arm_torque_limit` | `[30, 30, 25, 18, 8, 8, 4]` | Arm torque limit (Nm) of the impedance torque (gravity compensation comes on top): the most a joint pushes back when held away from its target. The arm is stiff, its compliance comes from this limit |
| `joint_impedance_torso_stiffness` | `[400]*6` | Torso stiffness (Nm/rad), with `use_torso` |
| `joint_impedance_torso_torque_limit` | `[270, 270, 270, 120, 120, 120]` | Torso torque limit (Nm): the URDF effort limits |
| `joint_impedance_torso_hold` | `False` | Joint mode without `use_torso`: hold the torso with JointImpedance (torso gains above) where it is at the first action after connect / ready pose |
| `joint_impedance_damping_ratio` | `1.0` | Damping ratio ζ (1.0 = critical, < 1 overshoots) |
| `joint_impedance_torso_damping_ratio` | `None` | Damping ratio of the torso, if it differs |
| `joint_impedance_wrist_velocity_limit_scale` | `10.0` | Multiplies the velocity limit of the last joint of each arm |

**EE mode** (`action_mode="ee"`) — CartesianImpedance commands, one solver each for the torso, right arm and left arm

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ee_auto_action_period` | `True` | Measure the interval between actions and use it as the action period |
| `ee_action_period` | `1/15` | Action period (s): the starting value, or the fixed value with `ee_auto_action_period=False` |
| `ee_min_time_factor` | `1.02` | `minimum_time` = action period × this factor |
| `ee_hold_time` | `1.0` | The command keeps holding this long (s) if the stream stalls |
| `ee_reset_position_threshold` / `ee_reset_rotation_threshold` | `0.1` m / `0.5` rad | A target jump beyond this re-references the solver to the robot's state |
| `ee_arm_stiffness` / `ee_arm_torque_limit` / `ee_arm_damping_ratio` | `[1075,990,580,265,190,205,148]` / `[30,30,25,18,8,8,4]` / `1.0` | Arm solver joint gains, used for both arms. Stiffness and torque limit are the joint impedance values |
| `ee_arm_target_gains` | `(3.0, 2π, 150, 80π)` | Arm target limits: linear / angular velocity, linear / angular acceleration |
| `ee_right_arm_joint_limits` / `ee_left_arm_joint_limits` | elbow `(-2.6, -0.5)` | Extra joint limits (rad) given to the arm solvers |
| `ee_null_right_arm_deg` / `ee_null_left_arm_deg` | — | Nullspace joint target of each arm (deg) |
| `ee_nullspace_weight` / `ee_nullspace_stiffness` / `ee_nullspace_damping_ratio` | `[2,2,2,2,2,2,1]` / `0.2` / `1.0` | Nullspace gains |
| `ee_torso_stiffness` / `ee_torso_torque_limit` / `ee_torso_damping_ratio` | `[1700]*6` / `[600]*6` / `1.0` | Torso solver joint gains |
| `ee_torso_target_gains` | `(1.0, π/2, 20, 40π)` | Torso target limits (same order as the arm) |
| `ee_torso_joint_limits` | — | Extra joint limits (rad) given to the torso solver |

**Whole-body mode** (`action_mode="wholebody"`) — one CartesianImpedance command over torso + both arms. The action period, `ee_min_time_factor` and the `ee_reset_*` thresholds are shared with EE mode

| Parameter | Default | Description |
|-----------|---------|-------------|
| `wb_stiffness` / `wb_torque_limit` | `[400]*6+[60]*14` / `[500]*6+[30]*14` | Joint gains of the 20 body joints `[torso \| right \| left]` |
| `wb_damping_ratio` | `None` | Joint damping ratio; `None` keeps the controller default |
| `wb_torso_target_gains` / `wb_arm_target_gains` | `(1.0, π/2, 10, 20π)` / `(2.0, 2π, 20, 80π)` | Target limits: linear / angular velocity, linear / angular acceleration |
| `wb_joint_limits` | `torso_1` `[-30°, 90°]`, `torso_2` `[-150°, -0.2 rad]` | Extra joint limits (rad) given to the solver |
| `wb_nullspace_weight` / `wb_nullspace_stiffness` / `wb_nullspace_damping` | `[2,2,2]` / `0.2` / `0.2` | Weight of the `arm_0..2` nullspace targets from the action, per arm (torso and `arm_3..6` weight 0) |
| `wb_hold_time` | `0.5` | Body and head commands keep holding this long (s) if the stream stalls |

**Mobile base** (`use_mobile_base=True`) — SE2Velocity commands

| Parameter | Default | Description |
|-----------|---------|-------------|
| `mobile_base_hold_time` | `0.5` | The base keeps the last velocity this long (s) after the stream stops |
| `mobile_base_max_linear_velocity` | `0.6` | Clamp of the x / y speed (m/s) |
| `mobile_base_max_angular_velocity` | `1.4` | Clamp of the yaw rate in rad/s (≈ 80 deg/s), whatever `theta_vel_unit` is |
| `mobile_base_linear_acceleration_limit` / `mobile_base_angular_acceleration_limit` | `None` | SE2 acceleration limits (m/s², rad/s²), applied when both are set |

**Robot profile** — `profile_out`, `profile_in`, `profile_mode`, `profile_force`:
see [Keeping robots consistent](#keeping-robots-consistent-robot-profile).

### Teleoperator (`Rby1LeaderArmConfig`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `version` | `"1.2"` | Robot version of the paired follower (sets init pose). Use `"1.3"` with the YPR wrist leader arm |
| `leader_arm_model` | `"auto"` | Attached leader arm: `leader_arm` (original wrist), `leader_arm_ypr` (YPR wrist) or `auto` (from the robot's version: v1.3 / v1.4 of any model → `leader_arm_ypr`, others → `leader_arm`; no robot information → `leader_arm` with a warning) |
| `leader_arm_models_dir` | `None` | Directory with `<model>/model.urdf`, searched before the installed `rby1-sdk`, an `rby1-sdk` source checkout and `~/rby1-sdk/models` |
| `leader_arm_model_path` | `None` | The leader arm URDF file itself; wins over `RBY1_LEADER_ARM_MODEL` and the search above. With `leader_arm_model=auto` its model is its folder name, but a URDF with `<mimic>` joints is always `leader_arm_ypr` |
| `right_wrist_offset_deg` / `left_wrist_offset_deg` | model default | Zero offset of the last joint (robot `arm_6` = leader + offset): +90° / −90° for `leader_arm`, 0° / 0° for `leader_arm_ypr` |
| `right_init_q_deg` / `left_init_q_deg` | robot ready pose | Leader init pose (deg): the robot's ready pose (`ready_body_deg` of [`robot.yaml`](#settings-of-one-robot-robotyaml), else the one of `version`) minus the wrist offset. With a `--robot.ready_body_deg` on the command line, give these two as well: otherwise the robot goes there first and then to the leader arm's pose. It must lie inside the leader arm URDF's joint limits, or `connect()` fails before the 12 V supply is switched on |
| `use_right_arm` | `True` | Read right arm joints |
| `use_left_arm` | `True` | Read left arm joints |
| `use_torso` | `False` | Output a fixed torso target (set it together with `--robot.use_torso=true`) |
| `torso_target_deg` | robot ready pose (`[0, 0, 0, 20, 0, 0]`) | The torso target (deg, `torso_0..5`); `ready_body_deg` of `robot.yaml` applies here too |
| `use_gripper` | `True` | Read gripper state from trigger buttons |
| `use_right_gripper` / `use_left_gripper` | `True` | Per-side gripper action (a side whose arm or switch is off emits none); must match the robot's flags of the same name |
| `gripper_max_open` | `1.0` | Gripper action of a fully opened trigger: with `0.5` the gripper opens halfway and the dataset holds 0–0.5. The robot option of the same name keeps the action at 0–1 and limits the gripper itself; set only one of the two |
| `control_frequency` | `100.0` | Leader arm control loop frequency (Hz) |
| `init_duration` | `5.0` | Time (s) to reach ready pose on `connect()` |
| `resync_speed_deg_s` | `60.0` | Speed (deg/s per joint) at which the output catches up with the arm after a button press, when the arm was moved while the button was released |
| `return_to_zero_on_disconnect` | `true` | On disconnect (end of `lerobot-record` / `lerobot-teleoperate`) the leader arm moves to its zero position (all joints 0°, the arms hanging down) before its control loop stops. The robot does not follow this motion and it is not recorded |
| `return_speed_deg_s` | `30.0` | Peak joint speed (deg/s) of that return motion |
| `robot_address` | `"192.168.30.1:50051"` | Address of the robot the leader arm drives: used to switch on the 12 V supply and to read the joint limits |
| `auto_power_on_12v` | `True` | Switch on the robot's 12 V supply (leader arm power) on `connect()` |
| `require_robot_joint_limits` | `True` | Fail `connect()` when the joint limits cannot be read from the robot. `False`: warn and output targets without clipping (leader arm used without a robot) |
| `min_q_deg` / `max_q_deg` | leader arm range (14 values, right `arm_0..6` then left) | Where the leader arm's joints push back (deg, leader frame). At `connect()` they are narrowed to the robot's joint limits, `arm_6` shifted by the wrist offset (`right_wrist_offset_deg` / `left_wrist_offset_deg`), so the barrier sits where the robot stops. `leader_arm`: the `arm_6` defaults (right −260…80°, left −80…260°) cover the full robot range. `leader_arm_ypr`: `arm_5` ±50°, `arm_6` ±85° (the YPR wrist range) |

Joint limits are not stored in the plugins. The robot plugin and the leader arm both read
them from the robot (its URDF, so they match the model and version) at `connect()` and
clip joint targets to them. The leader arm connects to `robot_address` for this, reads
only, and disconnects before the robot plugin connects. `lerobot-record` stores the
teleoperator's action, so the recorded action is already inside the robot's limits.
`torso_target_deg` outside the robot's torso limits is an error at `connect()`.
The leader arm's barrier (`min_q_deg` / `max_q_deg`) is narrowed to the same limits, so the
arm pushes back where the robot stops instead of the output clipping silently; a joint whose
two ranges do not overlap is an error at `connect()`.

The leader arm has no torso joints. With `use_torso=True` on both the robot and the
leader arm, every action carries `torso_target_deg`, so the robot holds its torso there
and the dataset records the torso action a policy needs. If the torso is somewhere else
when teleoperation starts, the robot moves it to the target during the startup ramp
(`joint_startup_min_time`, 5 s by default).

### Observation / Action Keys

Keys follow the LeRobot naming convention:

| Kind | Key | Example |
|------|-----|---------|
| Joint position | `<joint>.pos` | `right_arm_0.pos`, `torso_0.pos` |
| Gripper position | `<gripper>.pos` | `right_gripper_0.pos` (1.0 = open) |
| Mobile base velocity | `x.vel`, `y.vel` (m/s), `theta.vel` (`theta_vel_unit`, deg/s by default; counter-clockwise +) | action only |
| Joint velocity (`use_velocity`) | `<joint>.vel` | `right_arm_0.vel` |
| Joint torque (`use_torque`) | `<joint>.torque` | `right_arm_0.torque` |
| Wrist force / torque (`use_ft_sensor`) | `<side>_ft.{fx,fy,fz,tx,ty,tz}` (N, Nm, sensor frame) | `right_ft.fx` |
| End-effector pose (`action_mode="ee"` / `"wholebody"`) | `<group>_ee.{x,y,z,wx,wy,wz}` | `right_ee.x` (`"wholebody"`: action only) |
| Arm nullspace target (`"wholebody"`) | `<side>_arm_0..2.null` | `right_arm_2.null` (action only) |
| Head position (`use_head`) | `head_<i>.pos` | `head_1.pos` |

`lerobot-record` stores the action the robot applied, not the one the teleoperator
sent: joint targets clipped to the robot's joint limits, gripper targets clipped to
0..1 and base velocities clamped to `mobile_base_max_*`. These are commands, not
measured positions (those are in the observation).

> [!WARNING]
> Datasets recorded before the `.pos` suffix was introduced use bare keys
> (`right_arm_0`). Feature names must match to append episodes, so **start a new
> dataset** rather than continuing an old one. Inference with a checkpoint trained
> on an older dataset still works — the key order is unchanged. `send_action` accepts
> both spellings.

## Rollout

Deploy a trained policy on the robot with `lerobot-rollout`:

```bash
lerobot-rollout \
  --robot.type=rby1 \
  --robot.address=192.168.30.1:50051 \
  --policy.path=<hf_username>/<policy_name>
```

Limitations:

- Requires **lerobot 0.7.0 or newer** (plugin 0.3.x and later). Plugin 0.2.x targets lerobot 0.6.1.
- `action_mode="ee"` and `"wholebody"` are **not supported**. Rollout keeps only `.pos` / `.vel` state and
  action features, and end-effector keys (`right_ee.x`, …) match neither — this is an
  upstream limitation that applies to LeRobot's own EE robots too.
- `use_torque=True` and `use_ft_sensor=True` datasets do not round-trip: rollout drops the
  `.torque` and `_ft.*` channels, so the state dimension will not match a policy trained
  on such a dataset. `connect()` logs a warning when one of them is set.

## Remote inference

Run the policy on a GPU machine and the robot loop on the UPC with lerobot's
remote inference (lerobot >= 0.7.0; it replaces the gRPC `lerobot-async-rby1`
package of plugin 0.2.x). The server loads a LeRobot checkpoint and admits one
client whose feature names, shapes and `semantics` string match the deployment
exactly, so generate the server config from the training dataset instead of
writing it by hand:

```bash
# 1. Inference machine (GPU)
pip install 'lerobot[core_scripts,remote]==0.7.1'
pip install -e lerobot-robot-rby1            # registers robot_type "rby1"
rby1-profile server-config --checkpoint <hf_user>/<policy> --out server.yaml
#   --dataset <root or hf_user/dataset> if the checkpoint's train_config.json does not name it
#   --semantics ... if the dataset has no RB-Y1 profile (default: the profile's semantics)
lerobot-policy-server --config_path=server.yaml      # listens on tcp/0.0.0.0:7447

# 2. Robot machine (UPC)
pip install 'lerobot[core_scripts,remote]==0.7.1'    # plus the plugins as above
lerobot-rollout \
  --robot.type=rby1 --robot.address=192.168.30.1:50051 \
  --robot.cameras='{...}' --robot.profile_in=<hf_user>/<dataset> \
  --inference.type=remote --inference.endpoint=tcp/<inference-host>:7447 \
  --inference.deployment=rby1 --inference.semantics=<semantics from server.yaml> \
  --inference.mode=chunk --fps=30 --task="<task description>"
```

`rby1-profile server-config` prints the matching `lerobot-rollout` flags. The
semantics string (e.g. `rby1-a-v12-radians-gripper01-v2`) is recorded in the
dataset's robot profile, written into `server.yaml` and checked at admission, so
a checkpoint trained on one robot configuration cannot be served to another.

Notes:

- RB-Y1 implements lerobot's command hold (`hold()`): when no fresh action is
  available (network stall, server fault) the arms keep their last target and the
  mobile base is stopped. This works in joint, EE and mobile-base configurations,
  which the generic position hold would reject.
- The 0.6.x async client's `aggregate_fn` / `chunk_size_threshold` have no
  counterpart; tune `--inference.chunk_merge={auto,append,aligned}`,
  `--inference.blend_steps/--inference.blend_weight` and `--inference.refill_seconds`
  instead. `--inference.encoding=jpeg` reduces camera bandwidth over Wi-Fi.
- Only LeRobot-native policies can be served. For NVIDIA GR00T and openpi (Pi0.5)
  policy servers, use one of the ZMQ clients below.
- Commands written for the 0.5.x / 0.6.x client
  (`python -m lerobot.async_inference.robot_client_demo ...`) keep working with
  [`lerobot-rby1-legacy/`](lerobot-rby1-legacy) installed.

### Clients for other policy servers

These clients speak the openpi / GR00T ZMQ protocol. They overlap: the first two are in use
on robots, `rby1-zmq-rollout` has only run with a fake robot so far.

| Client | Policies | Action modes | Keys |
|--------|----------|--------------|------|
| `rby1-robot-client-demo`, `rby1-robot-client` ([`lerobot-async-rby1/`](lerobot-async-rby1)) | Pi0.5, GR00T N1.6 | joint, both arms and grippers (16 values) | `s` ready pose, `f` resume, and more |
| `python -m lerobot_client_zmq.rollout` ([`lerobot-client-zmq/`](lerobot-client-zmq)) | Pi0.5, GR00T N1.6 | the same 16 values, or any layout from a dataset's `meta/info.json` (Pi0.5), also whole-body | `s` ready pose, `f` resume |
| `rby1-zmq-rollout` ([below](#whole-body--ee-policies-over-zmq)) | ACT (`rby1-act-policy-server`), any server with its observation keys | every mode, in the robot's feature order | — |

**Task sentences with a colon.** LeRobot's option parser reads `--task="Sort by color: red right"` as a
mapping, so the policy server gets `{'Sort by color': 'red right'}`. `lerobot-record --dataset.single_task=...`
stores the same form, so a model trained on such a dataset needs it: type the sentence as it was typed when
recording. The dataset's `meta/tasks.parquet` shows which form it has. To send a sentence with a colon unchanged,
put quotes inside the quotes: `--task='"Sort by color: red right"'`.

### Whole-body / EE policies over ZMQ

`lerobot-rollout` cannot drive `action_mode="wholebody"` or `"ee"` (see
[Rollout](#rollout)). For those modes `rby1-zmq-rollout` talks to a chunk policy
server directly and passes every action key to `send_action`:

```bash
pip install -e 'lerobot-robot-rby1[zmq]'     # pyzmq + msgpack; registers rby1-zmq-rollout
rby1-zmq-rollout \
  --robot.type=rby1 --robot.address=192.168.30.1:50051 \
  --robot.action_mode=wholebody \
  --robot.use_torso=true --robot.use_head=true --robot.use_mobile_base=true \
  --server=<inference-host>:5555
#   same --robot.* options as the recording (ready pose, gripper_max_open, base limits,
#   theta_vel_unit, ...)
```

The server speaks the openpi ZMQ protocol (msgpack over REQ/REP): `ping`, `reset`
and `get_action`, which takes `{"observation": {"observation.state": float32 (S,),
"observation.images.<camera>": uint8 (H, W, 3), "task": str}}` and returns
`{"actions": float32 (chunk, action_dim)}`. State and action vectors use the
robot's feature order, i.e. the order `lerobot-record` stores them in.
`rby1-act-policy-server --policy-path <policy>` (in
[`lerobot-async-rby1/`](lerobot-async-rby1)) serves a LeRobot ACT policy this way.

- The client first reaches the server, then connects the robot, reads one chunk
  while the robot stands still and waits for Enter. It stops there when the action
  dimension does not match the robot config, or when the first torso / hand target
  is more than `--max_start_jump_m` (0.2 m) from the measured pose.
- `--dry_run=true` does all of that and keeps querying the server, but sends no
  action.
- Inference runs off the control loop: the current chunk keeps executing while the
  server computes. A new chunk is requested every `--actions_per_chunk` (30)
  executed actions; the actions that became stale in the meantime are skipped. When
  the server stops answering, the robot holds its pose and the base stops (`hold()`).
- `--chunk_merge` decides what is executed while two chunks overlap:
  - `blend` (default): cross-fade from the old chunk to the new one over
    `--blend_steps` (10) ticks.
  - `ensemble`: ACT-style temporal ensembling, the weighted mean of every chunk
    that predicts the current tick; the k-th oldest weighs
    `exp(-ensemble_coeff * k)` (`--ensemble_coeff`, 0.01). Use it with
    `--actions_per_chunk=1`, which asks for a new chunk as soon as the last answer
    is in. A chunk's weight also ramps in and out over `--blend_steps`
    (`0`: the plain ACT weights).
  - `latest`: switch to the new chunk at once.

  End-effector rotation vectors are averaged as rotations, not component-wise.
- `--fps` must be the dataset fps (30).

## Keeping robots consistent (robot profile)

A policy behaves the same only if the robot that runs it is configured like
the robot that recorded its dataset. The plugin can write a **robot profile**
(`rby1_profile.json`) into the dataset and compare it with the robot at
inference time. The profile contains:

- the robot: model, firmware version, core / SDK versions, URDF hash and joint
  limits, joint-driver PID gains
- every core parameter (`get_parameter_list`), e.g. command cutoff frequencies,
  velocity / acceleration / torque limit scaling, canceling times, friction
  compensation
- the full `Rby1Config` and the plugin's hard-coded constants (ready pose)
- the teleoperator config (recorded only)

The file lives in the dataset's `meta/` folder, which `LeRobotDataset` uploads
and downloads with the rest of the metadata, so it travels with the dataset.

```bash
# Record: write the profile into the dataset
lerobot-record ... --dataset.root=<root> \
  --robot.profile_out=<root>/meta/rby1_profile.json \
  --teleop.profile_out=<root>/meta/rby1_profile.json

# Inference: compare the robot with the dataset's profile (a dataset root,
# a Hugging Face dataset repo id, or a profile file)
lerobot-rollout ... --robot.profile_in=<hf_user>/<dataset> --robot.profile_mode=check
```

`profile_mode`:

| Mode | Behaviour |
|------|-----------|
| `check` (default) | Logs every difference. Fails before the robot moves if the observation/action layout (`use_*`, `action_mode`, camera names / size / rotation) or the firmware version differ. Model A vs M, gains, limits, core parameters, URDF and PID gains only warn. |
| `apply` | As `check`, then adopts the profile's behaviour settings (gains, limits, timing) and core parameters. Core parameters are set for this session only (`write_db=False`) and restored on disconnect; URDF and PID gains are never changed. |
| `off` | No comparison. |

One dataset holds one profile: recording into a dataset whose profile differs
fails unless `--robot.profile_force=true`, which keeps the original and writes a
time-stamped extra profile. Without `profile_out` the profile is written to
`~/.cache/rby1_lerobot/profiles/` (or `$RBY1_PROFILE_DIR`).

The `rby1-profile` command works without recording:

```bash
rby1-profile export --out robot.json --robot.address=192.168.30.1:50051   # read-only, no motion
rby1-profile attach robot.json --dataset <root or hf_user/dataset>
rby1-profile diff <hf_user>/<dataset> robot.json   # exit code 1 on layout / firmware mismatch
```

The joint position command cutoff (`joint_position_cutoff_frequency`, default
5 Hz) is now also applied for the session only and restored on disconnect;
earlier versions wrote 5 Hz to the robot's stored parameters.

## Compatibility

| Plugin version | LeRobot | Python | Notes |
|----------------|---------|--------|-------|
| 0.4.0 and later | 0.7.1 | 3.12, 3.13 | Tested in CI. `theta.vel` in deg/s (LeRobot mobile-base convention); recorded actions are the commands the robot applied. |
| 0.4.0 and later | newest 0.7.x, `main` (next release) | 3.12 | Tested weekly in CI on `main` and `dev`. |
| 0.3.1 | 0.7.0 | 3.12, 3.13 | Also runs on 0.7.1, but there `theta.vel` is rad/s, so LeRobot's keyboard / gamepad base teleop turns the base at the wrong speed. Remote inference via lerobot's `lerobot-policy-server` / `--inference.type=remote`. Config fields grouped by controller, torso command in joint mode, measured EE action period, joint limits read from the robot. |
| 0.2.x | 0.6.1 | 3.12, 3.13 | Legacy: last version with the gRPC `lerobot-async-rby1` package. |
| 0.1.x | 0.4 – 0.6.0 | ≥ 3.10 | Bare joint keys (no `.pos` suffix), unmaintained. |

### Versioning and releases

The plugins use their own [semantic version](https://semver.org/) (both packages
share one version), and every [GitHub Release](https://github.com/RainbowRobotics/rby1-lerobot/releases)
names the LeRobot release it was tested against, e.g. `v0.2.0 — LeRobot 0.6.1`.

- **Minor** (`0.2.0 → 0.3.0`): support for a new LeRobot release, or a breaking change in
  the plugins (config fields, observation/action keys).
- **Patch** (`0.2.0 → 0.2.1`): fixes that keep the same LeRobot requirement and keys.
- Exception: 0.3.0 was withdrawn one day after it was published, and 0.3.1 is the first
  release of the 0.3 series. That is why 0.3.1 contains breaking changes (listed below).
  The 0.3.0 code is commit `13d68d4`.

To install the plugins for a given release, check out its tag:

```bash
git clone --branch v0.2.0 https://github.com/rainbowrobotics/rby1-lerobot.git
```

Releasing (maintainers): bump `version` in the two `pyproject.toml` files (and the
teleoperator's `lerobot_robot_rby1>=` requirement), update the table above, merge to
`main`, then push a `vX.Y.Z` tag on `main`. The release workflow checks that the tag
matches the package versions, runs CI and publishes the GitHub Release.

Supporting a new LeRobot release (maintainers): the tested releases are listed once, in
`[tool.rby1-lerobot] lerobot-tested` of `lerobot-robot-rby1/pyproject.toml`; its lowest
entry is the lower bound of the `lerobot>=` requirement and its highest is the release
the README installs. CI runs a job per tested release and fails when the requirements,
that list, the README install commands or the first row of the table above disagree
(`python .github/scripts/lerobot_versions.py check` runs the same check locally). The
weekly CI run also installs the newest release inside the requirement and upstream
`main`, so a new 0.7.x release shows up there first.

Breaking changes in 0.2.0 (besides the `.pos` keys and the lerobot/Python pins):
the `reset_*_arm_on_record` options and the EE whole-body solver (`ee_whole_body`,
`wb_joint_*`, `*_target_gains_wb`, `min_time_factor_wb`) were removed, and
`min_time_factor_pc` / `torso_target_gains_pc` / `arm_target_gains_pc` were renamed to
`min_time_factor` / `torso_target_gains` / `arm_target_gains`.

Breaking change in 0.3.0: the `lerobot-async-rby1` package (`rby1-policy-server`,
`rby1-robot-client`, `rby1-robot-replay`, gRPC + GR00T/Pi0.5 ZMQ backends) was removed;
lerobot 0.7.0 dropped the gRPC AsyncInference service it was built on. Use lerobot's remote
inference instead (see [Remote inference](#remote-inference)). The old package is in the git
history (`git show v0.2.0:lerobot-async-rby1/`).

Breaking changes in 0.3.1 (compared with the withdrawn 0.3.0):

- **`Rby1Config` fields renamed** so the name says which controller a field belongs to.
  Update `--robot.<field>` arguments and config files. `use_impedance`, `torso_impedance`
  (now `joint_impedance_torso_hold`), `startup_ramp_duration` and `startup_min_time` are still
  accepted under their old names, with a warning:

  | 0.3.0 | 0.3.1 |
  |-------|-------|
  | `startup_ramp_duration`, `startup_min_time`, `normal_min_time` | `joint_startup_ramp_duration`, `joint_startup_min_time`, `joint_min_time` |
  | `acceleration_limit_scale` | `joint_acceleration_limit_scale` |
  | `use_impedance`, `impedance_damping_ratio` | `use_joint_impedance`, `joint_impedance_damping_ratio` |
  | `impedance_stiffness` (20 values: torso, right, left) | `joint_impedance_torso_stiffness` (6) + `joint_impedance_arm_stiffness` (7, both arms) |
  | `impedance_torque_limit` (20 values) | `joint_impedance_torso_torque_limit` (6) + `joint_impedance_arm_torque_limit` (7) |
  | `wrist_velocity_limit_scale` | `joint_impedance_wrist_velocity_limit_scale` |
  | `ee_dt`, `min_time_factor` | `ee_action_period`, `ee_min_time_factor` |
  | `torso_stiffness`, `torso_torque_limit`, `torso_damping_ratio`, `torso_joint_limits`, `torso_target_gains` | the same names with an `ee_` prefix |
  | `right_arm_stiffness` + `left_arm_stiffness` (and `_torque_limit`, `_damping_ratio`) | `ee_arm_stiffness`, `ee_arm_torque_limit`, `ee_arm_damping_ratio` (one value for both arms) |
  | `right_arm_joint_limits`, `left_arm_joint_limits`, `arm_target_gains` | `ee_right_arm_joint_limits`, `ee_left_arm_joint_limits`, `ee_arm_target_gains` |
  | `null_right_arm_deg`, `null_left_arm_deg`, `nullspace_*` | the same names with an `ee_` prefix |

- **Joint mode commands the torso** when `use_torso=True`: the action starts with
  `torso_0..5.pos`. In 0.3.0 the torso was only observed, so datasets and policies recorded
  in joint mode with `use_torso=True` have a different action layout; use plugin 0.3.0
  (commit `13d68d4`) with them. The leader arm now accepts `use_torso=True` and outputs a fixed torso target.
- **EE mode measures the action period** instead of assuming 15 Hz
  (`ee_auto_action_period=False` restores the fixed period).
- **Joint limits are read from the robot** instead of constants in the plugins. The old
  constants were wrong for `torso_2` (−150°..90°, the robot has −140°..80°) and for the
  Model M v1.3 wrist (`arm_5`, `arm_6`). The leader arm now needs to reach the robot at
  `--teleop.robot_address` on `connect()`; set `--teleop.require_robot_joint_limits=false`
  to use it without a robot.
- **Arm impedance defaults changed**: the arm is now stiff and gets its compliance from
  the torque limit. `joint_impedance_arm_stiffness` is `[1075, 990, 580, 265, 190, 205, 300]`
  (was `[150]*7`; larger towards the base) and `joint_impedance_arm_torque_limit` is
  `[30, 30, 25, 18, 8, 8, 8]` (was `[40]*7`), with `use_joint_impedance=True`. EE mode uses
  the same values: `ee_arm_stiffness` was `[80,80,80,60,60,60,60]` and `ee_arm_torque_limit`
  `[40,40,40,30,30,30,30]`. Pass the old values (e.g.
  `--robot.joint_impedance_arm_stiffness='[150,150,150,150,150,150,150]'`) to keep the old
  behaviour, e.g. for a policy trained on data recorded with it.
  The joint impedance torso torque limits are now the URDF effort limits
  `[270, 270, 270, 120, 120, 120]` (was `[500]*6`).
- Robot profiles written by 0.3.0 are still read: field names are converted on load, and
  `profile_mode=apply` restores the fixed EE period they were recorded with.

Changes in 0.4.0:

- **Requires lerobot 0.7.1** (`lerobot>=0.7.1,<0.8`). To stay on lerobot 0.7.0, use the
  `v0.3.1` tag and the install steps in its README
  (`git clone --branch v0.3.1 https://github.com/rainbowrobotics/rby1-lerobot.git`).
- **`theta.vel` is deg/s by default** (was rad/s), the LeRobot mobile-base convention, so
  LeRobot's keyboard / gamepad base teleop (see [Mobile base](#mobile-base-keyboard-or-gamepad))
  turns the base at the speed it asks for. `mobile_base_max_angular_velocity` stays in rad/s.
  The VR teleoperators turn the base as before and send the unit the robot takes. Code that
  sends `theta.vel` itself must convert (`math.degrees`) or set `--robot.theta_vel_unit=rad/s`.
- **Mobile-base datasets recorded with 0.3.x or the whole-body branch hold `theta.vel` in
  rad/s.** Use them, and the policies trained on them, with `--robot.theta_vel_unit=rad/s`:
  recording more episodes into such a dataset or passing it as `--robot.profile_in` with the
  other unit is refused. On a robot that always works with such data, put
  `theta_vel_unit: rad/s` in its `robot.yaml`. Datasets without the base are not affected.
- **Semantics string ends in `-v2`** (e.g. `rby1-a-v12-radians-gripper01-v2`; `-v1` with a base in rad/s) for new
  datasets. Existing datasets keep the string in their profile, so their
  `rby1-profile server-config` output still matches.
- **Recorded actions are the applied commands** (LeRobot's `record_sent_action`): targets
  outside the joint limits, the gripper range or the base speed limits are stored as
  clamped, so a policy learns what the robot did. Datasets recorded with 0.3.x hold the
  teleoperator's actions; the robot profile check reports this as a warning.
- **The joint-driver PID gains are recorded.** The core serves them only while its control
  manager is idle, so `connect()` reads them before enabling it. A control manager left
  enabled by an earlier session is first brought to idle (a command it is still executing
  is cancelled, as the ready-pose move would do anyway) and then enabled again. Profiles
  from 0.3.x hold `<unavailable: ...>` there, which is not compared.
- **Per-side grippers** (`use_right_gripper` / `use_left_gripper`, default on). A gripper is
  used only if its arm is on too: with `use_<side>_arm=false` its gripper is no longer
  powered and homed at connect, so it may be absent. The observation / action keys of
  existing configurations do not change; profiles without the flags read as both on.
- **The leader arm model is chosen from the robot** (`leader_arm_model`, default `auto`):
  a v1.3 / v1.4 robot (any model) gets the YPR wrist leader arm (`leader_arm_ypr`, needs an `rby1-sdk`
  that ships this model), every other robot `leader_arm` as before. The YPR wrist has no
  wrist offset: `right_wrist_offset_deg` / `left_wrist_offset_deg`, the init pose and
  `min_q_deg` / `max_q_deg` now default to the chosen model's values (`None` in the config);
  explicit values still win, and with `leader_arm` nothing changes. The model, URDF and init
  pose are checked before the 12 V supply is switched on, and the profile's `teleop` section
  records what was chosen (`leader_arm`).
- **The leader arm's barrier follows the robot's joint limits** (`min_q_deg` / `max_q_deg`
  intersected with the robot limits, `arm_6` shifted by the wrist offset), and the `arm_6`
  defaults widen to right −260…80°, left −80…260° (were ±155°), so the
  wrist reaches the robot's full `arm_6` range. New datasets record the new values in the
  profile's `teleop` section (recorded only, not compared).

- **arm_6 impedance defaults halved** for the corrected arm_6 torque constant of the rby1
  core (0.0414 N·m/A; older cores use 0.0837 and report and command arm_6 torque at twice
  the real value). `joint_impedance_arm_stiffness` / `ee_arm_stiffness` end in `148`
  (was `300`) and `joint_impedance_arm_torque_limit` / `ee_arm_torque_limit` in `4`
  (was `8`), which is the same real stiffness and torque as before on a corrected core.
  On an older core the new values act as half; pass the old ones there
  (`--robot.joint_impedance_arm_stiffness='[1075,990,580,265,190,205,300]'`,
  `--robot.joint_impedance_arm_torque_limit='[30,30,25,18,8,8,8]'`). Saved robot profiles keep
  the values they were written with.

LeRobot commands that do not apply to RB-Y1:

- `lerobot-find-joint-limits` and `lerobot-setup-motors` target LeRobot motor-bus arms
  and do not support RB-Y1; joint limits come from the RB-Y1 URDF.
- `lerobot-calibrate` is a no-op (absolute encoders), but it still connects and moves
  the robot to the ready pose.

## Repository Layout

| Path | Description |
|------|-------------|
| [`lerobot-robot-rby1/`](lerobot-robot-rby1) | RB-Y1 follower robot plugin (`--robot.type=rby1`) |
| [`lerobot-teleoperator-rby1/`](lerobot-teleoperator-rby1) | RB-Y1 teleoperator plugins (`--teleop.type=rby1_leader_arm`, `--teleop.type=rby1_vr`, `--teleop.type=rby1_vr_wholebody`) |
| [`lerobot-async-rby1/`](lerobot-async-rby1) | Robot client for Pi0.5 (openpi) and GR00T policy servers over ZMQ |
| [`lerobot-client-zmq/`](lerobot-client-zmq) | Robot client for the same servers with the state / action layout of a dataset, also whole-body |
| [`lerobot-rby1-legacy/`](lerobot-rby1-legacy) | Optional: runs `python -m lerobot.async_inference...` commands with that client |
| [`Makefile`](Makefile), [`tools/`](tools), [`components.toml`](components.toml) | `make install`, `make doctor`, and the pinned plugins of other repositories |
| [`tests/`](tests) | Hardware-free tests using a fake `rby1_sdk` |

## Resources

- [Rainbow Robotics Website](https://rainbow-robotics.com/en/)
- [RB-Y1 Product Page](https://rainbow-robotics.com/en/products/rb-y1/)
- [RB-Y1 Documentation](https://rainbowrobotics.github.io/rby1-dev/)
- [LeRobot Documentation](https://huggingface.co/docs/lerobot)
- [LeRobot Installation Guide](https://huggingface.co/docs/lerobot/installation)

