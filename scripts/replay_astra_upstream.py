#!/usr/bin/env python
"""Replay Astra's tool calls using the installed LLM-LIBERO Episode/toolset.

Requires the server's llm-agent-memory and glimmer-ppo projects. This uses
that project's reward-instrumented LLM-LIBERO worker and this repo's reward.
Simulator/package versions and seeds must still match the original run for
results to be a faithful reproduction.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from replay_astra import read_trajectory
from glimmer_rl.config import RewardConfig
from glimmer_rl.reward import PhysicalState, step_reward


def physical_state(progress, *, success, lift_threshold):
    goals = progress.get('goals', [])
    satisfied = progress.get('satisfied', [])
    if len(goals) != len(satisfied):
        raise ValueError('Inconsistent upstream goal and predicate counts')
    pending = {str(goal).split()[1] for goal, ok in zip(goals, satisfied)
               if not ok and len(str(goal).split()) == 3}
    held = pending.intersection(progress.get('grasped_objects_of_interest', []))
    lifted = held.intersection(progress.get('lifted_objects_of_interest', []))
    return PhysicalState(
        success=success, n_satisfied=sum(bool(x) for x in satisfied),
        n_conditions=len(satisfied), holding_target=bool(held),
        # The upstream worker reports thresholded lift, not exact height.
        lift_height_m=lift_threshold if lifted else 0.0,
        reach_distance_m=progress.get('reach_m'),
        carry_distance_m=progress.get('carry_m'),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('examples', type=Path)
    parser.add_argument('--effort', choices=('low', 'medium'), default='medium')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = read_trajectory(args.examples, args.effort)
    from llm_agent_memory.episode import Episode
    from glimmer_ppo.sim.paper_embodiment import RewardLiberoEmbodiment

    args.out.mkdir(parents=True, exist_ok=False)
    cfg = RewardConfig()
    robot = None

    def factory(task_id, run_dir):
        nonlocal robot
        robot = RewardLiberoEmbodiment(task_id=task_id, output_dir=run_dir)
        return robot

    episode = Episode(0, 0, args.out / 'episode', factory=factory,
                      meta={'source': rows[0]['source'], 'replay': True})
    count, total = 0, 0.0
    repeated_invalid = False
    try:
        episode.start()
        previous = physical_state(robot.progress, success=episode.success,
                                  lift_threshold=cfg.lift_threshold_m)
        with (args.out / 'decisions.jsonl').open('w') as log:
            for row in rows:
                calls = row.get('target', {}).get('tool_calls', [])
                if len(calls) != 1:
                    raise ValueError(f"Call {row['call']}: expected exactly one tool call")
                function = calls[0]['function']
                arguments = function.get('arguments', {})
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                reply = episode.call(function['name'], arguments)
                invalid = reply.text.startswith('error:')
                current = physical_state(robot.progress, success=episode.success,
                                         lift_threshold=cfg.lift_threshold_m)
                reward = step_reward(previous, current, cfg, invalid=invalid,
                                     repeated_invalid=invalid and repeated_invalid)
                repeated_invalid = invalid
                total += reward.total
                count += 1
                item = {'source_call': row['call'], 'action': function,
                        'tool_result': reply.text, 'state_before': asdict(previous),
                        'state_after': asdict(current), 'raw_progress': robot.progress,
                        'reward': reward.total, 'parts': reward.parts,
                        'outcome': episode.outcome}
                log.write(json.dumps(item) + '\n')
                log.flush()
                print(f"{row['call']:3d} {function['name']} reward={reward.total:+.4f} "
                      f"goals={current.n_satisfied}/{current.n_conditions} "
                      f"holding={current.holding_target} outcome={episode.outcome}", flush=True)
                if invalid:
                    raise RuntimeError(f"Upstream tool rejected call {row['call']}: {reply.text}")
                previous = current
                if episode.over:
                    break
        summary = {'source': rows[0]['source'], 'controller': 'installed LLM-LIBERO toolset',
                   'source_calls': len(rows), 'replayed_calls': count, 'reward': total,
                   'outcome': episode.outcome, 'success': episode.success,
                   'note': 'Lift height is thresholded in the upstream worker; version and seed parity are unverified.'}
        (args.out / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
    finally:
        episode.close()


if __name__ == '__main__':
    main()
