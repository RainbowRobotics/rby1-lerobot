# lerobot-rby1-legacy

LeRobot removed `lerobot.async_inference` in 0.7.0. With this package installed, commands
written for it run the client in [`lerobot-async-rby1`](../lerobot-async-rby1):

```bash
python -m lerobot.async_inference.robot_client_demo --backend=pi05_zmq --robot.type=rby1 ...
python -m lerobot.async_inference.robot_client --backend=pi05_zmq --robot.type=rby1 ...
```

Every module below `lerobot.async_inference` is the module of the same name in
`lerobot_async_inference`, with the gains the old commands were used with
([list](../lerobot-async-rby1#old-commands)). A lerobot that still has its own `async_inference` keeps it.

`python -m lerobot.async_inference.policy_server` no longer serves a policy; it prints what
to use instead.
