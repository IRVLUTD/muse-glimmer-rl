#!/usr/bin/env python
"""Check upstream reset, observation, tool execution and reward without a model."""
import json
from pathlib import Path

from glimmer_rl.config import RunConfig
from glimmer_rl.upstream_env import UpstreamRobotEnv

cfg = RunConfig()
cfg.run_dir = Path('runs/upstream-env-check')
cfg.run_dir.mkdir(parents=True, exist_ok=True)
cfg.save()
env = UpstreamRobotEnv(cfg)
try:
    obs = env.reset()
    print('Initial observation:', obs.text, flush=True)
    print('Cameras:', len(obs.images), flush=True)
    x = float(env.robot.last['eef_state'][0])
    action = json.dumps({'name': 'move_to', 'arguments': {
        'targets': {'x': x}, 'note': 'Hold the current position for a motion-interface test.'}})
    result = env.step(action)
    print('Tool:', result.info['call'], 'invalid:', result.info['invalid_reason'])
    print('Reward:', result.reward, result.parts)
    print('State:', env._prev)
    assert len(obs.images) == 2, 'Expected both camera views'
    assert result.info['invalid_reason'] is None, 'Upstream tool rejected the command'
    print('Upstream environment check passed.')
finally:
    env.close()
