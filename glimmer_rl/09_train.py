#!/usr/bin/env python3
"""Build and launch the local Muse/PEAR GRPO recipe.

Without --execute, print the command without importing CUDA or launching Ray.
The installed, patched veRL environment and a running Ray cluster are required.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def build_command(args):
    if args.group_size < 2 or args.batch_groups < 1:
        raise ValueError("GRPO needs at least two rollouts per group and one group")
    if args.tp < 1 or args.rollout_gpus % args.tp:
        raise ValueError("rollout GPUs per node must be divisible by positive TP")
    if min(args.trainer_gpus, args.rollout_gpus, args.trainer_nodes, args.rollout_nodes) < 1:
        raise ValueError("GPU and node counts must be positive")
    if min(args.updates, args.prompt_tokens, args.response_tokens) < 1:
        raise ValueError("updates and token budgets must be positive")
    model, run, work = (str(p.expanduser().resolve()) for p in (args.model, args.run_dir, args.work_dir))
    family = getattr(args, "family", "muse")
    sequence_parallel = getattr(args, "sequence_parallel", 1)
    if sequence_parallel < 1 or args.trainer_gpus % sequence_parallel:
        raise ValueError("trainer GPUs per node must be divisible by positive sequence parallel size")
    context_tokens = args.prompt_tokens + args.response_tokens
    training_tokens_per_gpu = (context_tokens + sequence_parallel - 1) // sequence_parallel
    replicas = args.rollout_nodes * args.rollout_gpus // args.tp
    # The async refill admits whole GRPO groups, so its global session cap
    # must accommodate at least rollout.n trajectories.
    minimum_sessions = 1 if family == "qwen-lora" else 4
    sessions_per_replica = max(minimum_sessions, (args.group_size + replicas - 1) // replicas)
    if family == "qwen-lora":
        data = str(ROOT / "pear/envs/libero/configs/libero_gso_all.json")
        validation = str(ROOT / "pear/envs/libero/configs/libero_goal_val.json")
        module = "pear.rollout.server,pear.models.qwen3_5.tool_parser"
        model_config = "+qwen_lora_ada=config"
    else:
        data = str((ROOT / "glimmer_rl/02_libero_task0_state0.json").resolve())
        validation = data
        module = "pear.rollout.server,pear.models.muse_glimmer.tool_parser"
        model_config = "+muse_glimmer=config"
    overrides = [
        model_config, f"actor_rollout_ref.model.path={json.dumps(model)}",
        f"run_dir={json.dumps(run)}", f"data.train_files=[{json.dumps(data)}]",
        f"data.val_files=[{json.dumps(validation)}]", f"data.train_batch_size={args.batch_groups}",
        f"data.max_prompt_length={args.prompt_tokens}", f"data.max_response_length={args.response_tokens}",
        f"actor_rollout_ref.rollout.max_model_len={args.prompt_tokens + args.response_tokens}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={args.batch_groups}",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
        f"actor_rollout_ref.actor.ppo_max_token_len_per_gpu={training_tokens_per_gpu}",
        f"actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size={sequence_parallel}",
        f"actor_rollout_ref.rollout.n={args.group_size}",
        f"actor_rollout_ref.rollout.dtype={args.dtype}",
        f"++actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype={args.dtype}",
        "++actor_rollout_ref.actor.fsdp_config.mixed_precision.reduce_dtype=float32",
        "++actor_rollout_ref.actor.fsdp_config.mixed_precision.buffer_dtype=float32",
        f"trainer.nnodes={args.trainer_nodes}", f"trainer.n_gpus_per_node={args.trainer_gpus}",
        f"actor_rollout_ref.rollout.nnodes={args.rollout_nodes}",
        f"actor_rollout_ref.rollout.n_gpus_per_node={args.rollout_gpus}",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={args.tp}",
        f"trainer.total_training_steps={args.updates}",
        f"trainer.default_local_dir={json.dumps(run + '/checkpoints')}",
        "trainer.project_name=muse-glimmer-rl", f"trainer.experiment_name={json.dumps(Path(run).name)}",
        'trainer.logger=[console,file,tensorboard' + (',wandb]' if args.wandb else ']'),
        f"run_sizes.sessions_per_replica={sessions_per_replica}", "algorithm.filter_groups.max_num_gen_batches=4",
        "transfer_queue.backend.SimpleStorage.num_data_storage_units=2",
        f"actor_rollout_ref.rollout.multi_turn.tool_config_path={json.dumps(str(ROOT / 'pear/envs/libero/configs/tool_config.yaml'))}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES={json.dumps(module)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH={json.dumps(str(ROOT) + ':' + str(ROOT / '3rdparty/verl/src'))}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.LIBERO_PYTHON={json.dumps(work + '/envs/libero/bin/python')}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.LIBERO_CONFIG_PATH={json.dumps(work + '/envs/libero/etc/libero')}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.LIBERO_MESA_DIR={json.dumps(work + '/envs/mesa')}",
    ]
    if args.stream_optimizer:
        if family == "qwen-lora":
            raise ValueError("the Qwen LoRA pilot uses ordinary AdamW; leave streamed optimizer disabled")
        overrides += ["actor_rollout_ref.actor.fsdp_config.stream_optimizer_states=true",
                      "actor_rollout_ref.actor.fsdp_config.optimizer_offload_step=true"]
    if getattr(args, "log_weight_space", False):
        if args.trainer_nodes != 1 or args.rollout_nodes != 1:
            raise ValueError("weight-space collection currently supports the single-node pilot only")
        overrides += ["actor_rollout_ref.actor.fsdp_config.weight_space_logging=true",
                      f"++ray_kwargs.ray_init.runtime_env.env_vars.PEAR_WEIGHT_LOG_DIR={json.dumps(run + '/weight-space')}"]
    if args.wandb:
        overrides += [f"++ray_kwargs.ray_init.runtime_env.env_vars.WANDB_BASE_URL={json.dumps(getattr(args, 'wandb_base_url', 'https://api.forge.coreweave.com'))}"]
        entity = getattr(args, "wandb_entity", None)
        if entity:
            overrides += [f"++ray_kwargs.ray_init.runtime_env.env_vars.WANDB_ENTITY={json.dumps(entity)}"]
    # PEAR's unmodified turn records include text/reasoning/tool actions under
    # sim/. veRL also dumps the completed training batch beside them.
    if family == "qwen-lora":
        overrides += [f"trainer.rollout_data_dir={json.dumps(run + '/rollouts')}",
                      "run_sizes.seqs_per_session=1",
                      # Match the upstream model recipe: 512px frames use 256 image tokens.
                      f"+actor_rollout_ref.rollout.limit_images={context_tokens // 256}",
                      "+data.apply_chat_template_kwargs.enable_thinking=true",
                      '++ray_kwargs.ray_init.runtime_env.env_vars.PEAR_LOG_TURNS="1"']
    return [sys.executable, "-m", "pear.trainer.main", *overrides, *args.overrides]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", choices=["muse", "qwen-lora"], default="muse")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--trainer-gpus", type=int, required=True)
    ap.add_argument("--rollout-gpus", type=int, required=True)
    ap.add_argument("--trainer-nodes", type=int, default=1)
    ap.add_argument("--rollout-nodes", type=int, default=1)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--sequence-parallel", type=int, default=1)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--batch-groups", type=int, default=2)
    ap.add_argument("--updates", type=int, default=1)
    ap.add_argument("--prompt-tokens", type=int, default=4096)
    ap.add_argument("--response-tokens", type=int, default=8192)
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb-base-url", default="https://api.forge.coreweave.com")
    ap.add_argument("--wandb-entity", default="maylynn-the-university-of-texas-at-dallas")
    ap.add_argument("--log-weight-space", action="store_true")
    ap.add_argument("--stream-optimizer", action="store_true", help="Opt into CPU-state chunked AdamW after its GPU parity test passes")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--compose-only", action="store_true", help="Resolve the real Hydra configuration without starting Ray or loading weights")
    ap.add_argument("overrides", nargs="*", help="Additional Hydra overrides")
    args = ap.parse_args()
    try:
        command = build_command(args)
    except ValueError as exc:
        ap.error(str(exc))
    print(shlex.join(command), flush=True)
    if args.compose_only:
        if args.execute:
            ap.error("choose --compose-only or --execute")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + ":" + str(ROOT / "3rdparty/verl/src")
        return subprocess.call([*command, "--cfg", "job", "--resolve"], cwd=ROOT, env=env)
    if not args.execute:
        return 0
    model = args.model.expanduser().resolve()
    if not (model / "config.json").is_file():
        ap.error("local model config.json is missing; download the selected checkpoint first")
    config = json.loads((model / "config.json").read_text())
    expected_type = "qwen3_5" if args.family == "qwen-lora" else "muse_glimmer"
    if config.get("model_type") != expected_type:
        ap.error(f"selected family requires model_type={expected_type}, found {config.get('model_type')}")
    subprocess.run(["bash", str(ROOT / "3rdparty/verl/scripts/checkout_verl.sh"), "--check"], check=True)
    # Check capacity before the trainer can wait indefinitely for placement groups.
    import ray
    ray.init(address=os.environ.get("RAY_ADDRESS", "auto"), ignore_reinit_error=True)
    resources = ray.cluster_resources()
    required = args.trainer_gpus * args.trainer_nodes + args.rollout_gpus * args.rollout_nodes
    ray.shutdown()
    if resources.get("GPU", 0) < required or not all(resources.get(k, 0) > 0 for k in ("trainer", "rollout", "libero")):
        ap.error(f"Ray needs {required} total GPUs and trainer/rollout/libero resources; found {resources}")
    run = args.run_dir.expanduser().resolve()
    if args.family == "qwen-lora" and (run / "launch.json").exists():
        ap.error("this pilot run was already launched; use a fresh --run-dir so diagnostics cannot mix attempts")
    run.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT) + ":" + str(ROOT / "3rdparty/verl/src")
    parser_module = "pear.models.qwen3_5.tool_parser" if args.family == "qwen-lora" else "pear.models.muse_glimmer.tool_parser"
    environment["VERL_USE_EXTERNAL_MODULES"] = "pear.rollout.server," + parser_module
    environment["RAY_ADDRESS"] = environment.get("RAY_ADDRESS", "auto")
    environment["PEAR_LOG_DIR"] = str(run / "sim")
    environment["LOCAL_DIR"] = str(args.work_dir.expanduser().resolve() / "cache" / args.family)
    (run / "launch.json").write_text(json.dumps({"command": command, "model": str(model)}, indent=2))
    # Apply PEAR's cache/compiler/library environment before importing CUDA packages.
    shell = 'source "$1/scripts/gpu_process_variables.sh" "$2"; shift 2; exec "$@"'
    return subprocess.call(["bash", "-e", "-c", shell, "muse", str(ROOT), sys.prefix, *command], cwd=ROOT, env=environment)


if __name__ == "__main__":
    raise SystemExit(main())
