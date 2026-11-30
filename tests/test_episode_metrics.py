import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from pear.agent_loop.episode import Episode
from pear.trainer.episode_metrics import EpisodeMetricReader, append_episode, append_rewards, log_trace_artifact


class EpisodeMetricTests(unittest.TestCase):
    def test_all_completed_rewards_and_trace_ids_survive_without_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'sim'
            reader = EpisodeMetricReader(directory)
            with patch.dict('os.environ', {'PEAR_LOG_DIR': str(directory)}):
                for success in (False, False, True):
                    episode = Episode({'suite': 'libero_goal', 'task_id': 0, 'trial_id': 0})
                    result = {'actions': [[0, 0, 0, 0, 0, 0, 1]], 'rewards': [float(success)], 'done': True}
                    episode.update(result)
                    append_rewards(episode, {'arm': {'gripper': 1}}, result)
                    append_episode(episode, {'uid': 'prompt-group', 'step': 0, 'end_reason': 'env'})
            metrics = reader.read_metrics()
            self.assertEqual(metrics['episodes/completed_total'], 3)
            self.assertAlmostEqual(metrics['episodes/reward_mean'], 1/3)
            self.assertEqual(metrics['episodes/reward_min'], 0)
            self.assertEqual(metrics['episodes/reward_max'], 1)
            self.assertEqual(reader.read_metrics(), {})
            episodes = [json.loads(line) for line in next(directory.glob('episodes_*.jsonl')).read_text().splitlines()]
            rewards = [json.loads(line) for line in next(directory.glob('rewards_*.jsonl')).read_text().splitlines()]
            self.assertEqual([row['uid'] for row in episodes], [row['uid'] for row in rewards])
            self.assertTrue(all(row['prompt_uid'] == 'prompt-group' for row in episodes))
            # Includes the two failures, irrespective of whether GRPO uses their group.
            self.assertEqual([row['training_reward'] for row in episodes], [0., 0., 1.])

    def test_unfinished_json_line_is_consumed_only_when_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            reader = EpisodeMetricReader(directory)
            row = {'training_reward': 0, 'success': False, 'chunk_rewards': [0], 'num_chunks': 1,
                   'executed_steps': 1, 'end_reason': 'budget'}
            text = json.dumps(row)
            path = directory / 'episodes_1.jsonl'
            path.write_text(text[:12])
            self.assertEqual(reader.read_metrics(), {})
            with path.open('a') as stream:
                stream.write(text[12:] + '\n')
            self.assertEqual(reader.read_metrics()['episodes/end_reason/budget'], 1)

    def test_upload_attaches_reasoning_rewards_and_actions_to_existing_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for name in ('sim/turns_1.jsonl', 'sim/rewards_1.jsonl', 'sim/episodes_1.jsonl',
                         'rollouts/batch.jsonl', 'launch.json', 'sim/video.mp4', '.env'):
                path = run / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('{}')
            added, logged = [], []
            artifact = SimpleNamespace(add_file=lambda path, name: added.append(name))
            wandb = SimpleNamespace(run=SimpleNamespace(id='abc', log_artifact=logged.append),
                                    Artifact=lambda *args, **kwargs: artifact)
            with patch.dict('sys.modules', {'wandb': wandb}):
                log_trace_artifact(run)
            self.assertIn('sim/rewards_1.jsonl', added)
            self.assertIn('sim/turns_1.jsonl', added)
            self.assertIn('rollouts/batch.jsonl', added)
            self.assertNotIn('sim/video.mp4', added)
            self.assertNotIn('.env', added)
            self.assertEqual(logged, [artifact])


if __name__ == '__main__':
    unittest.main()
