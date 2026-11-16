#!/usr/bin/env python
"""
author: May Lynn Espinola
email : maylynnespinola {at} gmail {dot} com
PPO on one LIBERO task from one fixed initial state.

    source scripts/env.sh
    .venv/bin/python scripts/train_ppo.py --run-dir runs/task0_state11

Resume from the newest checkpoint in a run folder:

    .venv/bin/python scripts/train_ppo.py --run-dir runs/task0_state11 --resume
"""

from __future__ import annotations

import argparse
import html
import importlib.metadata
import json
import platform
import random
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from glimmer_rl import checkpoint
from glimmer_rl.live import publish
from glimmer_rl.config import RunConfig
from glimmer_rl.libero_env import Observation, RobotEnv
from glimmer_rl.policy import GlimmerPolicy
from glimmer_rl.ppo import (
    compute_gae,
    kl_penalty,
    normalize,
    policy_loss,
    value_loss,
)
from glimmer_rl.sim.libero_worker import WorkerCrashed


@dataclass
class Decision:
    """One model call, with everything PPO needs to re-score it.

    `observations` and `replies` are list snapshots, not deep copies:
    the Observation objects are shared with every other decision in the
    episode, so this costs list overhead rather than duplicated images.
    """

    observations: list[Observation]
    replies: list[str]
    response_ids: torch.Tensor
    old_logprobs: torch.Tensor
    value: float
    reward: float
    done: bool
    advantage: float = 0.0
    ret: float = 0.0
    parts: dict = field(default_factory=dict)
    episode: int = 0
    number: int = 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ======================================================================
# collection
# ======================================================================


def collect(env, policy, cfg, log, *, episode_limit=None, tracker=None,
            episode_offset=0, decision_offset=0, call_cap=None) -> tuple[list[Decision], dict]:
    """Collect at least decisions_per_update decisions.

    Collection continues past the target until the current episode ends,
    so the buffer always finishes on a terminal decision. That removes
    the need for a bootstrap value on the final entry -- and a bootstrap
    would cost an extra forward pass to produce anyway.
    """
    buffer: list[Decision] = []
    episode_start = 0
    episodes = 0
    successes = 0
    crashed = 0
    outcomes: dict[str, int] = {}
    episode_reward = 0.0
    episode_training_reward = 0.0
    episode_decisions = 0
    episode_started = time.monotonic()
    observed_decisions = 0

    observations = [env.reset()]
    replies: list[str] = []

    while True:
        publish(cfg, env, observations, replies, phase="generating")
        act = policy.act(observations, replies)

        # Frozen-base log-probs for the KL term, on the SAME tokens we
        # just sampled.
        with policy.base_only():
            base_logprobs, _ = policy.score(
                observations, replies, act.response_ids, with_grad=False
            )
        kl = kl_penalty(act.logprobs, base_logprobs.cpu(), cfg.ppo)

        if not buffer:
            replay, replay_value = policy.score(
                observations, replies, act.response_ids, with_grad=False
            )
            if replay.shape != act.logprobs.shape or not torch.isfinite(replay).all():
                raise RuntimeError("PPO replay produced invalid token log probabilities")
            if replay.numel():
                difference = (replay.cpu() - act.logprobs).abs().max().item()
                print(f"[check] generation/replay max logprob difference={difference:.6f}", flush=True)
                if difference > 0.1:
                    raise RuntimeError("Generation and replay probabilities differ; PPO ratios would be invalid")
            if not torch.isfinite(replay_value):
                raise RuntimeError("PPO replay produced a non-finite value")

        previous_state = env._prev
        try:
            result = (env.step(act.reply, truncated=True) if act.truncated
                      else env.step(act.reply))
        except WorkerCrashed as exc:
            # Infrastructure failure, not a policy failure. Drop every
            # decision from this episode: scoring them would teach the
            # policy that crashing the simulator ends a bad episode
            # cheaply.
            print(f"[worker] crashed ({exc}); discarding episode")
            log.write(json.dumps({"kind": "episode_discarded", "reason": str(exc)}) + "\n")
            log.flush()
            del buffer[episode_start:]
            crashed += 1
            env.worker.restart()
            observations = [env.reset()]
            replies = []
            episode_start = len(buffer)
            episode_reward = episode_training_reward = 0.0
            episode_decisions = 0
            episode_started = time.monotonic()
            continue

        if call_cap and not result.done and episode_decisions + 1 >= call_cap:
            # Smoke runs: stop the episode here without telling the model
            # its budget is tiny. A 2-call budget in the prompt made it
            # spend its replies arguing the task was impossible.
            result.done, result.outcome = True, "call_cap"

        publish(cfg, env, observations, replies + [act.reply],
                phase="decision complete", result=result, kl=kl, previous_state=previous_state)

        buffer.append(
            Decision(
                observations=list(observations),
                replies=list(replies),
                response_ids=act.response_ids,
                old_logprobs=act.logprobs,
                value=act.value,
                reward=result.reward - kl,
                done=result.done,
                parts={**result.parts, "kl": -kl},
                episode=episode_offset + episodes + 1,
                number=episode_decisions + 1,
            )
        )
        observed_decisions += 1
        episode_decisions += 1
        episode_reward += result.reward
        episode_training_reward += result.reward - kl

        log.write(
            json.dumps(
                {
                    "kind": "decision",
                    "episode": episode_offset + episodes + 1,
                    "decision": episode_decisions,
                    "response_tokens": int(act.response_ids.numel()),
                    "truncated": bool(act.truncated),
                    "reward": result.reward,
                    "kl": kl,
                    "training_reward": result.reward - kl,
                    "value": act.value,
                    "parts": result.parts,
                    "reply": act.reply,
                    "state_before": asdict(previous_state),
                    "state_after": asdict(env._prev),
                    "done": result.done,
                    "outcome": result.outcome,
                    "success": result.success,
                    **result.info,
                }
            )
            + "\n"
        )
        log.flush()

        if tracker:
            import wandb
            values = {'decision/index': decision_offset + observed_decisions,
                      'decision/reward': result.reward, 'decision/training_reward': result.reward - kl,
                      'decision/value': act.value, 'decision/kl_penalty': kl,
                      'decision/response_tokens': int(act.response_ids.numel()),
                      'decision/goals_satisfied': result.info.get('n_satisfied', 0),
                      'decision/holding': int(bool(result.info.get('holding')))}
            values['decision/reply'] = wandb.Html('<pre>' + html.escape(act.reply) + '</pre>')
            values.update({f'decision/reward_{k}': v for k, v in result.parts.items()})
            tracker.log(values)

        if result.done:
            episodes += 1
            successes += int(result.success)
            outcomes[result.outcome] = outcomes.get(result.outcome, 0) + 1
            episode_record = {'episode': episode_offset + episodes,
                              'reward': episode_reward, 'training_reward': episode_training_reward,
                              'decisions': episode_decisions, 'success': bool(result.success),
                              'outcome': result.outcome, 'sim_steps': result.info.get('sim_steps'),
                              'duration_s': time.monotonic() - episode_started}
            with (cfg.run_dir / 'episodes.jsonl').open('a') as episode_log:
                episode_log.write(json.dumps(episode_record) + '\n')
            if tracker:
                tracker.log({'episode/index': episode_offset + episodes,
                             **{f'episode/{k}': v for k, v in episode_record.items()
                                if k not in ('episode', 'outcome') and v is not None}})
            print(f"[episode {episode_offset + episodes}] outcome={result.outcome} "
                  f"reward={episode_reward:+.3f} calls={episode_decisions}", flush=True)
            if len(buffer) >= cfg.ppo.decisions_per_update or (episode_limit and episodes >= episode_limit):
                break
            observations = [env.reset()]
            replies = []
            episode_start = len(buffer)
            episode_reward = episode_training_reward = 0.0
            episode_decisions = 0
            episode_started = time.monotonic()
        else:
            replies = replies + [act.reply]
            observations = observations + [result.obs]

    advantages, returns = compute_gae(
        [d.reward for d in buffer],
        [d.value for d in buffer],
        [d.done for d in buffer],
        cfg.ppo,
    )
    for decision, advantage, ret in zip(buffer, advantages, returns):
        decision.advantage, decision.ret = advantage, ret
    with (cfg.run_dir / 'targets.jsonl').open('a') as target_log:
        for decision, advantage, ret in zip(buffer, advantages, returns):
            target_log.write(json.dumps({'episode': decision.episode, 'decision': decision.number,
                                         'value': decision.value, 'advantage': advantage,
                                         'return_target': ret, 'reward': decision.reward}) + '\n')

    return buffer, {
        "decisions": len(buffer),
        "episodes": episodes,
        "successes": successes,
        "success_rate": successes / episodes if episodes else 0.0,
        "crashed_episodes": crashed,
        "outcomes": outcomes,
        "mean_reward": float(np.mean([d.reward for d in buffer])),
        "mean_value": float(np.mean([d.value for d in buffer])),
        "mean_advantage": float(np.mean(advantages)),
        "mean_return_target": float(np.mean(returns)),
        "observed_decisions": observed_decisions,
    }


# ======================================================================
# optimization
# ======================================================================


def optimize(policy, optimizer, buffer, cfg, update_index) -> dict:
    # Transformer checkpointing is active only in training mode. Disable
    # dropout separately, and always return to eval mode for sampling.
    with policy.optimization_mode():
        return _optimize_training_mode(policy, optimizer, buffer, cfg, update_index)


def _optimize_training_mode(policy, optimizer, buffer, cfg, update_index) -> dict:
    advantages = normalize([d.advantage for d in buffer])
    value_only = update_index < cfg.ppo.value_warmup_updates

    totals = {"policy_loss": 0.0, "value_loss": 0.0, "clipfrac": 0.0, "approx_kl": 0.0}
    steps = 0
    head = getattr(policy, "value_head", None)
    head_ids = {id(p) for p in head.parameters()} if head is not None else set()
    squared = {True: 0.0, False: 0.0}
    checked_training_mode = False

    for _ in range(cfg.ppo.epochs_per_update):
        order = np.random.permutation(len(buffer))

        for start in range(0, len(buffer), cfg.ppo.minibatch_decisions):
            batch = order[start : start + cfg.ppo.minibatch_decisions]
            optimizer.zero_grad(set_to_none=True)

            for index in batch:
                decision = buffer[index]
                new_logprobs, new_value = policy.score(
                    decision.observations, decision.replies, decision.response_ids
                )
                if not checked_training_mode and new_logprobs.numel():
                    difference = (new_logprobs.detach().cpu() - decision.old_logprobs).abs().max().item()
                    print(f"[check] training-mode/replay max logprob difference={difference:.6f}", flush=True)
                    if not np.isfinite(difference) or difference > 0.1:
                        raise RuntimeError("Training-mode and behavior probabilities differ; PPO ratios would be invalid")
                    checked_training_mode = True
                vloss = value_loss(new_value, decision.value, decision.ret, cfg.ppo)

                if value_only:
                    # Value-only warmup. NOTE: gradients still reach
                    # LoRA through the shared backbone, so this is not a
                    # frozen-actor phase -- do not report it as one.
                    ploss = torch.zeros((), device=new_value.device)
                    pstats = {"clipfrac": 0.0, "approx_kl": 0.0}
                else:
                    ploss, pstats = policy_loss(
                        new_logprobs,
                        decision.old_logprobs,
                        advantages[index],
                        cfg.ppo,
                    )

                loss = ploss + cfg.ppo.value_loss_weight * vloss
                (loss / len(batch)).backward()

                totals["policy_loss"] += float(ploss.detach())
                totals["value_loss"] += float(vloss.detach())
                totals["clipfrac"] += pstats["clipfrac"]
                totals["approx_kl"] += pstats["approx_kl"]
                steps += 1

            # Pre-clip norm, split by parameter group. One clip covers
            # both, so if the value head dominates it shrinks the policy
            # update with it -- this is how to tell.
            params = list(policy.trainable_parameters())
            squared = {True: 0.0, False: 0.0}
            for param in params:
                if param.grad is not None:
                    squared[id(param) in head_ids] += float(
                        param.grad.detach().float().pow(2).sum())
            grad_norm = torch.nn.utils.clip_grad_norm_(
                params, cfg.ppo.max_grad_norm, error_if_nonfinite=True,
            )
            optimizer.step()

    for key in totals:
        totals[key] /= max(1, steps)
    totals["grad_norm"] = float(grad_norm)
    totals["grad_norm_lora"] = squared[False] ** 0.5
    totals["grad_norm_value_head"] = squared[True] ** 0.5
    totals["value_only"] = value_only
    return totals


# ======================================================================
# entry point
# ======================================================================


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("runs/debug"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=None,
                        help="stop after this many completed episodes (including resumed episodes)")
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--call-cap", type=int, default=None,
                        help="smoke runs: end each episode after this many calls, "
                             "while the model is still told the real budget")
    parser.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    parser.add_argument("--wandb-project", default="muse-glimmer-rl")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = RunConfig.load(args.config) if args.config else RunConfig()
    cfg.run_dir = args.run_dir
    if args.updates is not None:
        cfg.ppo.total_updates = args.updates
    if args.save_every is not None:
        cfg.ppo.save_every = args.save_every
    if args.episodes is not None and args.episodes <= 0:
        parser.error('--episodes must be positive')
    if cfg.ppo.save_every <= 0:
        parser.error('--save-every must be positive')
    cfg.validate()
    if cfg.policy.temperature != 1.0 or cfg.policy.top_p != 1.0:
        raise ValueError("PPO scoring requires temperature=1 and top_p=1")
    if cfg.ppo.gamma != 1.0:
        raise ValueError("the current potential-based reward requires gamma=1")
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    if (cfg.run_dir / 'metrics.jsonl').exists() and not args.resume:
        raise FileExistsError('Run already has metrics; use --resume or a new --run-dir')
    cfg.save()
    set_seed(cfg.seed)

    print(
        f"[run] {cfg.run_dir}  reward={cfg.reward.name}  "
        f"task={cfg.task.benchmark}:{cfg.task.task_id} "
        f"state={cfg.task.init_state_id}"
    )

    if cfg.task.controller == "llm_libero":
        from glimmer_rl.upstream_env import UpstreamRobotEnv
        env = UpstreamRobotEnv(cfg)
    else:
        env = RobotEnv(cfg)
    policy = GlimmerPolicy(cfg.policy, env.system_prompt,
                           tools=getattr(env, "tools", None))
    policy_info = policy.summary()
    print(f"[policy] {json.dumps(policy_info)}")
    packages = {}
    for name in ('torch', 'transformers', 'peft', 'bitsandbytes', 'accelerate',
                 'inspect-robots-agent', 'inspect-robots-libero', 'llm-agent-memory', 'glimmer-ppo'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                                  text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    run_info = {'git_revision': revision, 'python': platform.python_version(),
                'packages': packages, 'cuda_runtime': torch.version.cuda,
                'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                'policy': policy_info}
    (cfg.run_dir / 'run_info.json').write_text(json.dumps(run_info, indent=2))
    optimizer = torch.optim.AdamW(
        list(policy.trainable_parameters()), lr=cfg.ppo.learning_rate
    )

    first_update = 0
    completed_episodes = 0
    completed_decisions = 0
    if args.resume:
        path = checkpoint.latest(cfg.run_dir)
        if path is None:
            raise FileNotFoundError('No checkpoint found to resume')
        else:
            state = checkpoint.load(path, policy=policy, optimizer=optimizer)
            first_update = state.update
            completed_episodes = int(state.metadata.get('total_episodes', 0))
            completed_decisions = int(state.metadata.get('total_decisions', 0))
            print(f"[resume] {path} at update {first_update}")

    metrics_path = cfg.run_dir / "metrics.jsonl"
    decisions_log = (cfg.run_dir / "decisions.jsonl").open("a")

    tracker = None
    wandb = None
    if args.wandb:
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError('Install wandb in the active environment to use --wandb') from exc
        tracker = wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                             name=cfg.run_dir.name, config=cfg.to_dict(), job_type='ppo')
        for scope in ('decision', 'episode', 'update'):
            tracker.define_metric(f'{scope}/index')
            tracker.define_metric(f'{scope}/*', step_metric=f'{scope}/index')
        tracker.config.update({'runtime': run_info}, allow_val_change=True)

    failed = True
    try:
        for update in range(first_update, cfg.ppo.total_updates):
            if args.episodes is not None and completed_episodes >= args.episodes:
                break
            remaining = None if args.episodes is None else args.episodes - completed_episodes
            buffer, rollout = collect(env, policy, cfg, decisions_log, episode_limit=remaining,
                                      tracker=tracker, episode_offset=completed_episodes,
                                      decision_offset=completed_decisions,
                                      call_cap=args.call_cap)
            completed_episodes += rollout['episodes']
            completed_decisions += rollout['observed_decisions']
            stats = optimize(policy, optimizer, buffer, cfg, update)

            row = {"update": update, "total_episodes": completed_episodes,
                   "total_decisions": completed_decisions, **rollout, **stats}
            with metrics_path.open("a") as handle:
                handle.write(json.dumps(row) + "\n")

            if tracker:
                tracker.log({'update/index': update + 1,
                             **{f'update/{k}': v for k, v in row.items()
                                if k != 'update' and isinstance(v, (int, float, bool))}})

            print(
                f"[{update:04d}] reward={row['mean_reward']:+.3f} "
                f"ep={row['episodes']} succ={row['successes']} "
                f"kl={row['approx_kl']:.4f} clip={row['clipfrac']:.3f} "
                f"gn={row['grad_norm']:.2f}"
                f" (lora {row['grad_norm_lora']:.2f}, head {row['grad_norm_value_head']:.2f})"
                + (
                    f" crashed={row['crashed_episodes']}"
                    if row["crashed_episodes"]
                    else ""
                )
                + ("  (value warmup)" if row["value_only"] else "")
            )

            final_episode = args.episodes is not None and completed_episodes >= args.episodes
            if (update + 1) % cfg.ppo.save_every == 0 or final_episode:
                checkpoint.save(
                    cfg.run_dir / "checkpoints" / f"update_{update + 1:05d}",
                    policy=policy,
                    optimizer=optimizer,
                    update=update + 1,
                    metadata={"reward_mode": cfg.reward.name, **rollout,
                              "total_episodes": completed_episodes,
                              "total_decisions": completed_decisions},
                )
        failed = False
    finally:
        decisions_log.close()
        env.close()
        if tracker:
            try:
                # Videos are finalized by the simulator when it closes.
                for index, video in enumerate(sorted((cfg.run_dir / 'upstream_episodes').rglob('*.mp4')), 1):
                    tracker.log({'playback/episode': index,
                                 'playback/video': wandb.Video(str(video), format='mp4')})
                artifact = wandb.Artifact(f'{cfg.run_dir.name}-logs', type='rollout-logs')
                for filename in ('config.json', 'run_info.json', 'episodes.jsonl', 'decisions.jsonl', 'targets.jsonl', 'metrics.jsonl'):
                    path = cfg.run_dir / filename
                    if path.exists():
                        artifact.add_file(str(path), name=filename)
                for name in ('episode.jsonl', 'protocol.json', 'result.json'):
                    for path in sorted((cfg.run_dir / 'upstream_episodes').rglob(name)):
                        artifact.add_file(str(path), name=str(path.relative_to(cfg.run_dir)))
                tracker.log_artifact(artifact)
            except Exception as exc:
                print(f'[wandb] Could not upload logs or video: {exc}', flush=True)
            finally:
                tracker.finish(exit_code=1 if failed else 0)


if __name__ == "__main__":
    main()
