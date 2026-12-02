#!/usr/bin/env bash
# cs94085: trainer/head/driver. cs94092: standalone rollout and CPU LIBERO.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
export WORK_DIR=${WORK_DIR:-/data3/may/pear-work}
export VERL_ENV="$WORK_DIR/envs/verl"
export LOCAL_DIR=${LOCAL_DIR:-$WORK_DIR/cache/two-host}
export RAY_TMPDIR=${RAY_TMPDIR:-$WORK_DIR/ray-two-host}
export TMPDIR=${TMPDIR:-/data3/may/pear-tmp}
export RAY_local_fs_capacity_threshold=${RAY_local_fs_capacity_threshold:-0.98}
export NUM_CPUS=${NUM_CPUS:-$(getconf _NPROCESSORS_ONLN)}
export OBJECT_STORE_GB=4
export LIBERO_SERVERS_PER_NODE=2
export PILOT_RUN=${PILOT_RUN:-/srv/nfs4/cgalab-cs94655/datadisk/may/muse-cluster/runs/qwen-85-92-g4-01}
export PILOT_GROUP_SIZE=${PILOT_GROUP_SIZE:-4}
TRAINER_IP=${TRAINER_IP:-10.176.140.100}
TRAINER_GPU_IDS=${TRAINER_GPU_IDS:-0,1,2,3}
ROLLOUT_GPU_IDS=${ROLLOUT_GPU_IDS:-1,2}
IFS=, read -r -a TRAINER_IDS <<< "$TRAINER_GPU_IDS"
IFS=, read -r -a ROLLOUT_IDS <<< "$ROLLOUT_GPU_IDS"
export PILOT_TRAINER_GPUS=${#TRAINER_IDS[@]}
export PILOT_ROLLOUT_GPUS=${#ROLLOUT_IDS[@]}
export PILOT_SEQUENCE_PARALLEL=$PILOT_TRAINER_GPUS
export PILOT_TP=$PILOT_ROLLOUT_GPUS
OVERRIDES=(actor_rollout_ref.rollout.gpu_memory_utilization=0.75
           actor_rollout_ref.rollout.standalone_gpu_memory_utilization=0.75
           algorithm.filter_groups.max_num_gen_batches=0
           +transfer_queue.backend.SimpleStorage.required_node_resource=trainer)
MODE=${1:-}
DRY_RUN=${CLUSTER_DRY_RUN:-0}
require_host() {
  if [[ "$DRY_RUN" != 1 && $(hostname -s) != "$1" ]]; then
    echo "Run '$MODE' on $1." >&2
    exit 1
  fi
}
run() {
  if [[ "$DRY_RUN" == 1 ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%s trainer_gpus=%s rollout_gpus=%s sp=%s driver=%s\n' \
      "${CUDA_VISIBLE_DEVICES:-}" "$PILOT_TRAINER_GPUS" "$PILOT_ROLLOUT_GPUS" \
      "$PILOT_SEQUENCE_PARALLEL" "${PEAR_DRIVER_RESOURCE:-}"
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}
case "$MODE" in
  check)
    require_host cs94085
    export RAY_ADDRESS="$TRAINER_IP:6379"
    run bash scripts/run_qwen_lora.sh check "${OVERRIDES[@]}"
    ;;
  gpu-check)
    require_host cs94085
    export CUDA_VISIBLE_DEVICES=${TRAINER_IDS[0]}
    run bash scripts/run_qwen_lora.sh gpu-check
    ;;
  head)
    require_host cs94085
    unset RAY_ADDRESS
    export CUDA_VISIBLE_DEVICES="$TRAINER_GPU_IDS"
    run bash scripts/start_ray_node.sh trainer
    ;;
  rollout)
    require_host cs94092
    unset RAY_ADDRESS
    export CUDA_VISIBLE_DEVICES="$ROLLOUT_GPU_IDS"
    run bash scripts/start_ray_node.sh rollout "$TRAINER_IP:6379"
    ;;
  train)
    require_host cs94085
    export CUDA_VISIBLE_DEVICES="$TRAINER_GPU_IDS"
    export RAY_ADDRESS="$TRAINER_IP:6379"
    # The controller/W&B driver stays with its existing credentials on 85.
    # Training workers use the separate 'trainer' resource, so this does not
    # take any of their custom-resource capacity.
    export PEAR_DRIVER_RESOURCE=pear_driver
    run bash scripts/run_qwen_lora.sh train "${OVERRIDES[@]}"
    ;;
  report)
    require_host cs94085
    run bash scripts/run_qwen_lora.sh report
    ;;
  *) echo "Usage: bash $0 {check|gpu-check|head|rollout|train|report}" >&2; exit 2 ;;
esac
