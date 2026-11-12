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
import json
import random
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ======================================================================
# collection
# ======================================================================


def collect(env, policy, cfg, log) -> tuple[list[Decision], dict]:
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
            result = env.step(act.reply)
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
            continue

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
            )
        )

        log.write(
            json.dumps(
                {
                    "kind": "decision",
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

        if result.done:
            episodes += 1
            successes += int(result.success)
            outcomes[result.outcome] = outcomes.get(result.outcome, 0) + 1
            if len(buffer) >= cfg.ppo.decisions_per_update:
                break
            observations = [env.reset()]
            replies = []
            episode_start = len(buffer)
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

    return buffer, {
        "decisions": len(buffer),
        "episodes": episodes,
        "successes": successes,
        "success_rate": successes / episodes if episodes else 0.0,
        "crashed_episodes": crashed,
        "outcomes": outcomes,
        "mean_reward": float(np.mean([d.reward for d in buffer])),
        "mean_value": float(np.mean([d.value for d in buffer])),
    }


# ======================================================================
# optimization
# ======================================================================


def optimize(policy, optimizer, buffer, cfg, update_index) -> dict:
    advantages = normalize([d.advantage for d in buffer])
    value_only = update_index < cfg.ppo.value_warmup_updates

    totals = {"policy_loss": 0.0, "value_loss": 0.0, "clipfrac": 0.0, "approx_kl": 0.0}
    steps = 0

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

                totals["policy_loss"] += float(ploss)
                totals["value_loss"] += float(vloss)
                totals["clipfrac"] += pstats["clipfrac"]
                totals["approx_kl"] += pstats["approx_kl"]
                steps += 1

            grad_norm = torch.nn.utils.clip_grad_norm_(
                list(policy.trainable_parameters()), cfg.ppo.max_grad_norm,
                error_if_nonfinite=True,
            )
            optimizer.step()

    for key in totals:
        totals[key] /= max(1, steps)
    totals["grad_norm"] = float(grad_norm)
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
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = RunConfig.load(args.config) if args.config else RunConfig()
    cfg.run_dir = args.run_dir
    if args.updates is not None:
        cfg.ppo.total_updates = args.updates
    cfg.validate()
    if cfg.policy.temperature != 1.0 or cfg.policy.top_p != 1.0:
        raise ValueError("PPO scoring requires temperature=1 and top_p=1")
    if cfg.ppo.gamma != 1.0:
        raise ValueError("the current potential-based reward requires gamma=1")
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save()
    set_seed(cfg.seed)

    print(
        f"[run] {cfg.run_dir}  reward={cfg.reward.name}  "
        f"task={cfg.task.benchmark}:{cfg.task.task_id} "
        f"state={cfg.task.init_state_id}"
    )

    env = RobotEnv(cfg)
    policy = GlimmerPolicy(cfg.policy, env.system_prompt)
    print(f"[policy] {json.dumps(policy.summary())}")
    optimizer = torch.optim.AdamW(
        list(policy.trainable_parameters()), lr=cfg.ppo.learning_rate
    )

    first_update = 0
    if args.resume:
        path = checkpoint.latest(cfg.run_dir)
        if path is None:
            print("[resume] no checkpoint found; starting fresh")
        else:
            state = checkpoint.load(path, policy=policy, optimizer=optimizer)
            first_update = state.update
            print(f"[resume] {path} at update {first_update}")

    metrics_path = cfg.run_dir / "metrics.jsonl"
    decisions_log = (cfg.run_dir / "decisions.jsonl").open("a")

    try:
        for update in range(first_update, cfg.ppo.total_updates):
            buffer, rollout = collect(env, policy, cfg, decisions_log)
            stats = optimize(policy, optimizer, buffer, cfg, update)

            row = {"update": update, **rollout, **stats}
            with metrics_path.open("a") as handle:
                handle.write(json.dumps(row) + "\n")

            print(
                f"[{update:04d}] reward={row['mean_reward']:+.3f} "
                f"ep={row['episodes']} succ={row['successes']} "
                f"kl={row['approx_kl']:.4f} clip={row['clipfrac']:.3f} "
                f"gn={row['grad_norm']:.2f}"
                + (
                    f" crashed={row['crashed_episodes']}"
                    if row["crashed_episodes"]
                    else ""
                )
                + ("  (value warmup)" if row["value_only"] else "")
            )

            if (update + 1) % cfg.ppo.save_every == 0:
                checkpoint.save(
                    cfg.run_dir / "checkpoints" / f"update_{update + 1:05d}",
                    policy=policy,
                    optimizer=optimizer,
                    update=update + 1,
                    metadata={"reward_mode": cfg.reward.name, **rollout},
                )
    finally:
        decisions_log.close()
        env.close()


if __name__ == "__main__":
    main()
