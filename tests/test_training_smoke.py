"""Small CPU-only check of rollout accounting and PPO without model weights."""
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

HAS_DEPS = all(importlib.util.find_spec(name) is not None for name in ('numpy', 'torch', 'PIL'))


@unittest.skipUnless(HAS_DEPS, 'training dependencies not installed')
class TrainingSmoke(unittest.TestCase):
    def test_optimization_mode_activates_checkpointing_and_restores_eval(self):
        import torch
        from glimmer_rl.policy import GlimmerPolicy

        policy = GlimmerPolicy.__new__(GlimmerPolicy)
        policy.model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(0.5))
        policy.model.eval()
        with self.assertRaisesRegex(RuntimeError, 'test'):
            with policy.optimization_mode():
                self.assertTrue(policy.model.training)
                self.assertTrue(policy.model[0].training)
                self.assertFalse(policy.model[1].training)
                raise RuntimeError('test')
        self.assertFalse(policy.model.training)

    def test_episode_limit_logs_and_update(self):
        import torch
        from glimmer_rl.config import RunConfig
        from glimmer_rl.libero_env import Observation, StepResult
        from glimmer_rl.policy import ActResult
        from glimmer_rl.reward import PhysicalState
        from scripts.train_ppo import collect, optimize

        class Env:
            def __init__(self):
                self._prev = PhysicalState(False, 0, 2, False, 0., .3, None)
                self.calls = 0
            def reset(self):
                self.calls = 0
                return Observation('initial')
            def step(self, reply):
                self.calls += 1
                done = self.calls == 2
                return StepResult(Observation('next'), 1. if done else -.005,
                    {'success': float(done), 'step_cost': -.005}, done, done,
                    'success' if done else None,
                    {'calls': self.calls, 'sim_steps': self.calls, 'n_satisfied': int(done),
                     'holding': False, 'call': 'move_to'})

        class Policy:
            def __init__(self):
                self.weight = torch.nn.Parameter(torch.tensor(0.0))
            def act(self, observations, replies):
                return ActResult('move_to()', torch.tensor([1]), torch.tensor([0.]), 0.)
            def base_only(self):
                return nullcontext()
            def optimization_mode(self):
                return nullcontext()
            def score(self, observations, replies, response_ids, with_grad=True):
                return self.weight.reshape(1), self.weight
            def trainable_parameters(self):
                yield self.weight

        with tempfile.TemporaryDirectory() as tmp:
            cfg = RunConfig()
            cfg.run_dir = Path(tmp)
            cfg.ppo.decisions_per_update = 64
            cfg.ppo.minibatch_decisions = 1
            cfg.ppo.epochs_per_update = 1
            cfg.ppo.value_warmup_updates = 0
            env, policy = Env(), Policy()
            log = io.StringIO()
            with patch('scripts.train_ppo.publish'):
                buffer, stats = collect(env, policy, cfg, log, episode_limit=1)
            self.assertEqual(stats['episodes'], 1)
            self.assertEqual(len(buffer), 2)
            self.assertEqual(json.loads((cfg.run_dir / 'episodes.jsonl').read_text())['decisions'], 2)
            targets = [json.loads(s) for s in (cfg.run_dir / 'targets.jsonl').read_text().splitlines()]
            self.assertEqual([t['decision'] for t in targets], [1, 2])
            optimizer = torch.optim.SGD([policy.weight], lr=.01)
            metrics = optimize(policy, optimizer, buffer, cfg, 0)
            self.assertTrue(torch.isfinite(torch.tensor(metrics['grad_norm'])))
            self.assertNotEqual(policy.weight.item(), 0.)


if __name__ == '__main__':
    unittest.main()
