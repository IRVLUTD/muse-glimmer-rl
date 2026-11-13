#!/usr/bin/env python
"""Replay an Astra SFT trajectory approximately through this repo's simulator.

The source controller differs: omitted position axes hold their measured
current value, omitted gripper holds its previous command, and this repo clips
motion and fixes orientation. This is an independent reward/simulator test,
not a faithful recreation of the source trajectory.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path


def read_trajectory(path, effort):
    rows = []
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            source = row.get("source", {})
            if (source.get("model") == "openai/gpt-6-astra"
                    and source.get("task_id") == 0 and source.get("init_state") == 0
                    and source.get("effort") == effort):
                rows.append(row)
    if not rows:
        raise ValueError(f"No task 0/state 0 Astra {effort} examples found")
    sources = {json.dumps(row['source'], sort_keys=True) for row in rows}
    if len(sources) != 1:
        raise ValueError("Multiple matching source episodes; select one explicitly before replay")
    rows.sort(key=lambda r: r['call'])
    if [r['call'] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Actions must have consecutive, unique call numbers starting at 1")
    return rows


def translate(row, hand, gripper, allow_orientation=False):
    calls = row.get('target', {}).get('tool_calls', [])
    if len(calls) != 1:
        raise ValueError(f"Call {row['call']}: expected exactly one tool call")
    fn = calls[0]['function']
    name = fn['name']
    args = fn.get('arguments', {})
    if isinstance(args, str):
        args = json.loads(args)
    if name in ('done', 'give_up'):
        return f'{name}()', gripper
    if name != 'move_to':
        raise ValueError(f"Call {row['call']}: unsupported action {name!r}")
    targets = args.get('targets', {})
    orientation = set(targets) & {'r00', 'r10', 'r20', 'r01', 'r11', 'r21'}
    unknown = set(targets) - {'x', 'y', 'z', 'gripper', 'r00', 'r10', 'r20', 'r01', 'r11', 'r21'}
    if unknown:
        raise ValueError(f"Call {row['call']}: unknown target dimensions {sorted(unknown)}")
    if orientation and not allow_orientation:
        raise ValueError(f"Call {row['call']} commands orientation {sorted(orientation)}; "
                         "this simulator holds orientation fixed. Use --allow-ignore-orientation "
                         "only to run an explicitly approximate replay.")
    values = [float(targets.get(axis, hand[i])) for i, axis in enumerate('xyz')]
    gripper = float(targets.get('gripper', gripper))
    if not all(math.isfinite(v) for v in [*values, gripper]):
        raise ValueError(f"Call {row['call']}: non-finite target")
    return f'move_to({values[0]:.9f}, {values[1]:.9f}, {values[2]:.9f}, {gripper:.9f})', gripper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('examples', type=Path)
    parser.add_argument('--effort', choices=['low', 'medium'], default='medium')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--allow-ignore-orientation', action='store_true')
    args = parser.parse_args()
    rows = read_trajectory(args.examples, args.effort)
    # Validate every action before creating the output directory or simulator.
    for row in rows:
        translate(row, (0., 0., 0.), 0., args.allow_ignore_orientation)

    from glimmer_rl.config import RunConfig
    from glimmer_rl.libero_env import RobotEnv
    from glimmer_rl.live import publish

    args.out.mkdir(parents=True, exist_ok=False)
    cfg = RunConfig()
    cfg.run_dir = args.out
    cfg.task.controller = 'simplified'
    cfg.task.task_id = 0
    cfg.task.init_state_id = 0
    cfg.save()
    print('Approximate replay: controller, clipping, orientation and timing differ from source.', flush=True)
    print('Source:', json.dumps(rows[0]['source']), flush=True)
    env = RobotEnv(cfg)
    total = 0.0
    completed = 0
    result = None
    try:
        obs = env.reset()
        observations, replies = [obs], []
        gripper = 0.0
        with (args.out / 'decisions.jsonl').open('w') as log:
            for row in rows:
                action, gripper = translate(row, obs.hand_position, gripper, args.allow_ignore_orientation)
                previous = env._prev
                result = env.step(action)
                total += result.reward
                completed += 1
                entry = {'source_call': row['call'], 'source_action': row['target'],
                         'replay_action': action, 'reward': result.reward, 'parts': result.parts,
                         'state_before': asdict(previous), 'state_after': asdict(env._prev),
                         'info': result.info, 'success': result.success, 'outcome': result.outcome}
                log.write(json.dumps(entry) + '\n')
                log.flush()
                publish(cfg, env, observations, replies + [action], phase='Astra replay',
                        result=result, previous_state=previous)
                print(f"{row['call']:3d} {action} reward={result.reward:+.4f} "
                      f"goals={env._prev.n_satisfied}/{env._prev.n_conditions} "
                      f"holding={env._prev.holding_target} outcome={result.outcome}", flush=True)
                if result.done:
                    break
                replies.append(action)
                obs = result.obs
                observations.append(obs)
    finally:
        env.close()
    summary = {'source': rows[0]['source'], 'approximate': True,
               'orientation_ignored': args.allow_ignore_orientation,
               'source_calls': len(rows), 'replayed_calls': completed,
               'reward': total, 'outcome': result.outcome if result else None,
               'success': result.success if result else False}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
