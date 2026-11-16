#!/usr/bin/env python
"""
author: May Lynn Espinola
email : maylynnespinola {at} gmail {dot} com
Evaluate a frozen policy. No training, no optimizer, no gradients.

    .venv/bin/python scripts/eval_task.py --out runs/eval_base --episodes 10
    .venv/bin/python scripts/eval_task.py --out runs/eval_u50 \
        --checkpoint runs/task0_state11/checkpoints/update_00050 --episodes 10

"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from glimmer_rl import checkpoint
from glimmer_rl.live import publish
from glimmer_rl.config import RunConfig
from glimmer_rl.libero_env import RobotEnv
from glimmer_rl.policy import GlimmerPolicy
from glimmer_rl.sim.libero_worker import WorkerCrashed
from glimmer_rl.starts import benchmark_start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="adapter to load; omit to evaluate base Glimmer",
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument(
        "--init-state",
        type=int,
        default=None,
        help="override the config's initial state",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = RunConfig.load(args.config) if args.config else RunConfig()
    cfg.run_dir = args.out
    if args.init_state is not None:
        cfg.task.init_state_id = args.init_state
    cfg.validate()
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if cfg.task.controller == "llm_libero":
        from glimmer_rl.upstream_env import UpstreamRobotEnv
        env = UpstreamRobotEnv(cfg)
    else:
        env = RobotEnv(cfg)
    policy = GlimmerPolicy(cfg.policy, env.system_prompt,
                           tools=getattr(env, "tools", None))
    print(f"[policy] {json.dumps(policy.summary())}")

    label = "base"
    if args.checkpoint is not None:
        checkpoint.load(args.checkpoint, policy=policy, restore_rng=False)
        label = str(args.checkpoint)
    print(
        f"[eval] policy={label} state={cfg.task.init_state_id} "
        f"episodes={args.episodes}"
    )

    episodes_log = (cfg.run_dir / "episodes.jsonl").open("a")
    successes = 0
    completed = 0
    crashed = 0
    outcomes: Counter[str] = Counter()

    try:
        for index in range(args.episodes):
            observations = [env.reset(benchmark_start(cfg.task))]
            replies: list[str] = []
            total = 0.0
            record = None

            try:
                while True:
                    publish(cfg, env, observations, replies, phase="generating")
                    act = policy.act(observations, replies)
                    print(
                        f"  episode {index}, reply {len(replies) + 1}: {act.reply}",
                        flush=True,
                    )
                    previous_state = env._prev
                    result = (env.step(act.reply, truncated=True) if act.truncated
                              else env.step(act.reply))
                    publish(
                        cfg,
                        env,
                        observations,
                        replies + [act.reply],
                        phase="decision complete",
                        result=result,
                        previous_state=previous_state,
                    )
                    total += result.reward
                    if result.done:
                        record = result
                        break
                    replies = replies + [act.reply]
                    observations = observations + [result.obs]
            except WorkerCrashed as exc:
                # Not a policy failure. Counted separately and excluded
                # from the denominator.
                print(f"  episode {index}: worker crashed ({exc})")
                crashed += 1
                env.worker.restart()
                episodes_log.write(
                    json.dumps({"episode": index, "outcome": "infrastructure_error"})
                    + "\n"
                )
                continue

            completed += 1
            successes += int(record.success)
            outcomes[record.outcome] += 1
            episodes_log.write(
                json.dumps(
                    {
                        "episode": index,
                        "success": bool(record.success),
                        "outcome": record.outcome,
                        "reward": total,
                        **record.info,
                    }
                )
                + "\n"
            )
            episodes_log.flush()
            print(
                f"  episode {index}: {record.outcome} "
                f"reward={total:+.3f} calls={record.info['calls']}"
            )
    finally:
        episodes_log.close()
        env.close()

    summary = {
        "policy": label,
        "init_state": cfg.task.init_state_id,
        "requested": args.episodes,
        "completed": completed,
        "successes": successes,
        "success_rate": successes / completed if completed else None,
        "infrastructure_errors": crashed,
        "outcomes": dict(outcomes),
    }
    (cfg.run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(
        f"\n{successes}/{completed} successes"
        + (f"  ({crashed} infrastructure errors excluded)" if crashed else "")
    )
    for outcome, count in outcomes.most_common():
        print(f"  {outcome:16s} {count}")


if __name__ == "__main__":
    main()
