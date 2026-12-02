#!/usr/bin/env bash
# Run on 92: wait for the dedicated trainer head before joining it.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
if [[ $(hostname -s) != cs94092 ]]; then
  echo "Run this worker on cs94092." >&2
  exit 1
fi
export PILOT_RUN=${PILOT_RUN:-/srv/nfs4/cgalab-cs94655/datadisk/may/muse-cluster/runs/qwen-85-92-g4-01}
export WORK_DIR=${WORK_DIR:-/data3/may/pear-work}
export ROLLOUT_GPU_IDS=${ROLLOUT_GPU_IDS:-2,3}
HEAD_ADDRESS=${HEAD_ADDRESS:-10.176.140.100:6379}
RAY="$WORK_DIR/envs/verl/bin/ray"
mkdir -p "$PILOT_RUN"
STATUS_FILE="$PILOT_RUN/head-status-92.txt"
exec > >(tee -a "$PILOT_RUN/ray-92.log") 2>&1
echo "Waiting for trainer head $HEAD_ADDRESS with pear_driver resource."
while true; do
  if CUDA_VISIBLE_DEVICES="" timeout -k 2s 15s "$RAY" status --address="$HEAD_ADDRESS" --verbose > "$STATUS_FILE" 2>&1 \
     && grep -q 'pear_driver' "$STATUS_FILE"; then
    break
  fi
  echo "$(date -Is) waiting for the dedicated head on cs94085"
  sleep 10
done
echo "Dedicated trainer head found; joining with GPUs $ROLLOUT_GPU_IDS."
bash scripts/run_qwen_two_hosts.sh rollout
