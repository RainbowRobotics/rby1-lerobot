#!/usr/bin/env bash
# Check policy server -> Zenoh -> lerobot-rollout -> RB-Y1 plugin on one machine, without a robot.
#
#   scripts/verify_remote_inference.sh                                   # tiny random-weight rby1_groot, CPU
#   scripts/verify_remote_inference.sh <checkpoint> <dataset> "<task>"   # a real checkpoint, GPU
#   scripts/verify_remote_inference.sh --tensorrt <checkpoint> <dataset> "<task>"   # served with TensorRT
#
# The robot is tests/fakes/rby1_sdk and the cameras are synthetic, so no hardware moves and the
# actions of a real checkpoint mean nothing here. Checks that actions reach the robot, and that
# a killed server ends the run with a hold and without further motion.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(mktemp -d)
SERVER=(lerobot-policy-server) NOTE="pi0.5 with compile_model compiles for minutes on its first start"
if [ "${1:-}" = --tensorrt ]; then
  shift
  [ -n "${1:-}" ] || { echo "--tensorrt needs a checkpoint and a dataset"; exit 2; }
  SERVER=(python "$ROOT/scripts/serve_tensorrt.py") NOTE="builds the TensorRT engines unless they are in the cache"
fi
CKPT=${1:-} DATASET=${2:-} TASK=${3:-pick up the red box} DEVICE=cuda SERVER_PID=
trap '[ -z "$SERVER_PID" ] || kill -9 "$SERVER_PID" 2>/dev/null || true' EXIT
export PYTHONPATH="$ROOT/tests/fakes${PYTHONPATH:+:$PYTHONPATH}" RBY1_FAKE_SUMMARY=1
export RBY1_PROFILE_DIR="$WORK/profiles" WANDB_MODE=disabled
python -c "import rby1_sdk; assert getattr(rby1_sdk, 'FAKE', False), rby1_sdk.__file__"
echo "logs: $WORK"

step() {  # step <name> <cmd...>
  local name=$1; shift
  if "$@" >"$WORK/$name.log" 2>&1; then echo "PASS $name"
  else echo "FAIL $name ($WORK/$name.log)"; tail -15 "$WORK/$name.log"; exit 1; fi
}
ROBOT=(--robot.type=rby1 --robot.address=stub.invalid:1)

if [ -z "$CKPT" ]; then
  export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1
  DEVICE=cpu DATASET=$WORK/ds
  CAMERAS='{"front": {"type": "fake", "fps": 30, "width": 640, "height": 480}, "right": {"type": "fake", "fps": 30, "width": 480, "height": 640}, "left": {"type": "fake", "fps": 30, "width": 480, "height": 640}}'
  step checkpoint python "$ROOT/tests/synthetic_vla.py" groot "$WORK/groot"
  step record lerobot-record "${ROBOT[@]}" --robot.cameras="$CAMERAS" \
    --robot.profile_out="$DATASET/meta/rby1_profile.json" --teleop.profile_out="$DATASET/meta/rby1_profile.json" \
    --teleop.type=rby1_leader_arm --teleop.robot_address=stub.invalid:1 \
    --teleop.init_duration=0.5 --teleop.startup_wait_time=0.5 \
    --dataset.repo_id=local/remote --dataset.root="$DATASET" --dataset.push_to_hub=false \
    --dataset.single_task="$TASK" --dataset.num_episodes=1 --dataset.episode_time_s=3 \
    --dataset.reset_time_s=1 --dataset.fps=30
  step train lerobot-train --policy.type=rby1_groot --policy.base_model_path="$WORK/groot" \
    --policy.vlm_processor_path="$WORK/groot/vlm" --policy.letter_box_transform=true \
    --policy.device=cpu --policy.use_bf16=false --policy.push_to_hub=false \
    --dataset.repo_id=local/remote --dataset.root="$DATASET" \
    --steps=2 --batch_size=2 --num_workers=0 --save_freq=2 --log_freq=1 --output_dir="$WORK/train"
  CKPT=$WORK/train/checkpoints/last/pretrained_model
fi

PORT=$(python -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); print(s.getsockname()[1])")
SEMANTICS_ARG=()
if [ -d "$DATASET" ] && [ ! -f "$DATASET/meta/rby1_profile.json" ]; then
  SEMANTICS_ARG=(--semantics rby1-a-v12-radians-gripper01-v2)  # what the fake robot reports
fi
step server_config rby1-profile server-config --checkpoint "$CKPT" --dataset "$DATASET" \
  --device "$DEVICE" --listen "tcp/127.0.0.1:$PORT" --out "$WORK/server.yaml" "${SEMANTICS_ARG[@]}"
SEMANTICS=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['semantics'])" "$WORK/server.yaml")
CAMERAS=$(python - "$WORK/server.yaml" <<'PY'
import json, sys, yaml
images = [f for f in yaml.safe_load(open(sys.argv[1]))["features"] if f["kind"] == "rgb"]
print(json.dumps({f["name"].rsplit(".", 1)[-1]: {"type": "fake", "fps": 30, "width": f["shape"][1],
                                                "height": f["shape"][0]} for f in images}))
PY
)

"${SERVER[@]}" --config_path="$WORK/server.yaml" >"$WORK/server.log" 2>&1 &
SERVER_PID=$!
echo "waiting for the policy server ($NOTE)"
until grep -q "Policy server ready" "$WORK/server.log"; do
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "FAIL server"; tail -15 "$WORK/server.log"; exit 1; }
  sleep 1
done
echo "PASS server"
grep -o "TensorRT engines ready.*" "$WORK/server.log" || true

ROLLOUT=(lerobot-rollout "${ROBOT[@]}" --robot.cameras="$CAMERAS" --inference.type=remote
         --inference.endpoint="tcp/127.0.0.1:$PORT" --inference.deployment=rby1
         --inference.semantics="$SEMANTICS" --inference.mode=chunk --fps=30 --task="$TASK"
         --return_to_initial_position=false)
step rollout timeout 120 "${ROLLOUT[@]}" --duration=6
grep -q "stream_commands=[1-9]" "$WORK/rollout.log" || { echo "FAIL no action reached the robot"; exit 1; }
echo "PASS actions reached the robot: $(grep -o 'stream_commands=[1-9][0-9]*' "$WORK/rollout.log" | tail -1)"

timeout 120 "${ROLLOUT[@]}" --duration=60 >"$WORK/server_lost.log" 2>&1 &
ROLLOUT_PID=$!
until grep -q "Rollout: loop" "$WORK/server_lost.log"; do  # logged every 5 s while the robot runs
  kill -0 "$ROLLOUT_PID" 2>/dev/null || { echo "FAIL server_lost"; tail -15 "$WORK/server_lost.log"; exit 1; }
  sleep 0.5
done
kill -9 "$SERVER_PID"; SERVER_PID=
if wait "$ROLLOUT_PID"; then echo "FAIL the rollout did not report the lost server"; exit 1; fi
if grep -q "Remote inference stopped" "$WORK/server_lost.log" &&
   grep -q "Skipping return-to-initial-position" "$WORK/server_lost.log" &&
   ! grep -q "Fault hold failed" "$WORK/server_lost.log"; then
  echo "PASS lost server: held, then ended without returning to the initial pose"
else
  echo "FAIL server_lost ($WORK/server_lost.log)"; tail -15 "$WORK/server_lost.log"; exit 1
fi
