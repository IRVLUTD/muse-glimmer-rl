#!/usr/bin/env bash
# Single-node Qwen pilot: full stage-one episode budget, two trajectories.
# Run check and gpu-check first; keep ray and train in separate tmux windows.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
export WORK_DIR=${WORK_DIR:-/data3/may/pear-work}
export TMPDIR=${TMPDIR:-/data3/may/pear-tmp}
export HF_HUB_CACHE=${HF_HUB_CACHE:-/data3/may/pear-hf-cache}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/data3/may/pear-uv-cache}
export WANDB_BASE_URL=${WANDB_BASE_URL:-https://api.forge.coreweave.com}
export WANDB_ENTITY=${WANDB_ENTITY:-maylynn-the-university-of-texas-at-dallas}
export WANDB_MODE=${WANDB_MODE:-online}
PILOT_PYTHON="$WORK_DIR/envs/verl/bin/python"
PILOT_MODEL=${PILOT_MODEL:-$WORK_DIR/models/Qwen3.8-27B}
PILOT_RUN=${PILOT_RUN:-runs/qwen-lora-01}
PILOT_TRAINER_GPUS=${PILOT_TRAINER_GPUS:-2}
PILOT_ROLLOUT_GPUS=${PILOT_ROLLOUT_GPUS:-2}
PILOT_SEQUENCE_PARALLEL=${PILOT_SEQUENCE_PARALLEL:-2}
PILOT_TP=${PILOT_TP:-2}
PILOT_GROUP_SIZE=${PILOT_GROUP_SIZE:-2}
mkdir -p "$TMPDIR" "$HF_HUB_CACHE" "$UV_CACHE_DIR" "$PILOT_RUN"
PILOT_ARGS=(--model "$PILOT_MODEL" --work-dir "$WORK_DIR" --run-dir "$PILOT_RUN"
            --trainer-gpus "$PILOT_TRAINER_GPUS" --rollout-gpus "$PILOT_ROLLOUT_GPUS"
            --sequence-parallel "$PILOT_SEQUENCE_PARALLEL" --tp "$PILOT_TP"
            --group-size "$PILOT_GROUP_SIZE"
            --wandb-base-url "$WANDB_BASE_URL" --wandb-entity "$WANDB_ENTITY" "${@:2}")
case "${1:-}" in
  check)
    rm -f "$PILOT_RUN/.config-checked" "$PILOT_RUN/.gpu-checked"
    bash 3rdparty/verl/scripts/checkout_verl.sh --check
    # Header inspection, small CPU tests and Hydra composition load no checkpoint or GPU model.
    CUDA_VISIBLE_DEVICES="" "$PILOT_PYTHON" glimmer_rl/14_lora_budget.py "$PILOT_MODEL" --json-out "$PILOT_RUN/lora-budget.json"
    for pattern in test_muse_launch.py test_two_host_launch.py 'test_weight*.py' test_episode_metrics.py test_model_outputs.py test_rollout_lmcache.py test_lora_budget.py test_memory_budget.py test_lora_export.py test_qwen_lora_head.py; do
      CUDA_VISIBLE_DEVICES="" "$PILOT_PYTHON" -m unittest discover -s tests -p "$pattern" -v
    done
    CUDA_VISIBLE_DEVICES="" "$PILOT_PYTHON" -m pytest -q \
      3rdparty/verl/src/tests/trainer/ppo/test_score_centering_workspace_on_cpu.py
    CUDA_VISIBLE_DEVICES="" "$PILOT_PYTHON" glimmer_rl/13_qwen_lora.py "${PILOT_ARGS[@]}" --compose-only > "$PILOT_RUN/config-check.log" 2>&1
    touch "$PILOT_RUN/.config-checked"
    echo "Configuration passed. Full config: $PILOT_RUN/config-check.log"
    ;;
  gpu-check)
    : "${CUDA_VISIBLE_DEVICES:?Select one allocated GPU for the small head parity test}"
    rm -f "$PILOT_RUN/.gpu-checked"
    "$PILOT_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "GPU check requires CUDA"'
    "$PILOT_PYTHON" -m unittest discover -s tests -p test_qwen_lora_head.py -v
    touch "$PILOT_RUN/.gpu-checked"
    ;;
  ray)
    : "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to the four GPUs allocated to this run}"
    "$PILOT_PYTHON" glimmer_rl/10_start_ray.py --work-dir "$WORK_DIR" --trainer-gpus "$PILOT_TRAINER_GPUS" --rollout-gpus "$PILOT_ROLLOUT_GPUS" 2>&1 | tee "$PILOT_RUN/ray.log"
    ;;
  train)
    : "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to the same four GPUs as the Ray head}"
    if [[ ! -f "$PILOT_RUN/.config-checked" ]]; then
      echo "Run '$0 check' successfully before training." >&2
      exit 1
    fi
    if [[ ! -f "$PILOT_RUN/.gpu-checked" ]]; then
      echo "Run '$0 gpu-check' successfully for this run before training the chunked head." >&2
      exit 1
    fi
    "$PILOT_PYTHON" glimmer_rl/13_qwen_lora.py "${PILOT_ARGS[@]}" --execute 2>&1 | tee "$PILOT_RUN/train.log"
    "$PILOT_PYTHON" glimmer_rl/15_weight_space.py "$PILOT_RUN" --require-update
    ;;
  report)
    "$PILOT_PYTHON" glimmer_rl/15_weight_space.py "$PILOT_RUN" --require-update
    ;;
  *) echo "Usage: bash $0 {check|gpu-check|ray|train|report}" >&2; exit 2 ;;
esac
