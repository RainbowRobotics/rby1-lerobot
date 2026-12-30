# Tests

Hardware-free tests for the RB-Y1 plugins. `fakes/rby1_sdk` is an in-process
stand-in for `rby1-sdk` (no sockets, no serial ports) that mirrors the subset of
the 0.10.0 API the plugins use; `fakes/lerobot-camera-fakecam` adds a synthetic
`"type": "fake"` camera.

```bash
pip install 'lerobot[core_scripts,training,remote]==0.7.1' pytest
pip install -e lerobot-robot-rby1 -e lerobot-teleoperator-rby1 \
  -e lerobot-async-rby1 -e lerobot-client-zmq -e lerobot-rby1-legacy \
  -e tests/fakes/lerobot-camera-fakecam

pytest tests lerobot-client-zmq/tests # unit tests (plugin discovery, config parsing, feature layout, send_action)
tests/cli_smoke.sh [workdir] # real lerobot CLIs: teleoperate, record, replay, calibrate, train, rollout
```

`tests/snapshots/features.json` freezes the observation/action key order. A
change there breaks existing datasets and checkpoints; regenerate it with
`RBY1_UPDATE_SNAPSHOTS=1 pytest tests/test_features.py` only on purpose.

`tests/data/field_motion.json` holds the commands that the plugin used on the robots until
12/2026 sent for one session. The old client commands must still send the same
(`test_robot_defaults.py`); `field_motion.py` tells how the file was written.

`components/` tests the plugins pinned in `components.toml` (skipped when they are not installed;
`make install WITH=<name>` installs them).

When the plugin starts calling a new `rby1_sdk` API, add it to the fake.
