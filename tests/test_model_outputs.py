import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from pear.trainer.model_outputs import ModelOutputView, split_generated_text


class ModelOutputTests(unittest.TestCase):
    def sdk(self):
        history = []
        logs = []
        sdk = SimpleNamespace(run=SimpleNamespace(summary={}, write_logs=logs.append), logs=logs,
                              log=lambda data, **kwargs: history.append((data, kwargs)),
                              Table=lambda **kwargs: kwargs)
        return sdk, history

    def test_live_summary_does_not_advance_history_and_table_joins_rewards(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            sdk, history = self.sdk()
            view = ModelOutputView(directory, sdk)
            turn = {'uid': 'episode-1', 'turn': 0, 'time': 1,
                    'env': {'suite': 'libero_goal', 'task_id': 0, 'trial_id': 0},
                    'text': '<think>Move toward the target.</think>```json\n{"arm": {"x": 1}}\n```'}
            (directory / 'turns_1.jsonl').write_text(json.dumps(turn) + '\n')
            view.publish_summary()
            self.assertEqual(history, [])
            self.assertEqual(sdk.run.summary['live/reasoning'], 'Move toward the target.')
            self.assertIn('```json', sdk.run.summary['live/model_output'])
            self.assertNotIn('live/chunk_reward', sdk.run.summary)
            self.assertEqual(len(sdk.logs), 1)
            self.assertIn('Move toward the target.', sdk.logs[0])
            view.publish_summary()
            self.assertEqual(len(sdk.logs), 1)
            reward = {'uid': 'episode-1', 'turn': 1, 'action': {'arm': {'x': 1}}, 'chunk_reward': 0.0}
            (directory / 'rewards_1.jsonl').write_text(json.dumps(reward) + '\n')
            (directory / 'episodes_1.jsonl').write_text('{"uid":"episode-1","success":false}\n')
            view.log_table(step=1)
            table = history[-1][0]['outputs/model_replies']
            row = dict(zip(table['columns'], table['data'][0]))
            self.assertEqual(row['decision'], 1)
            self.assertEqual(row['chunk_reward'], 0.0)
            self.assertIs(row['episode_success'], False)
            self.assertEqual(json.loads(row['tool_action']), reward['action'])
            self.assertEqual(history[-1][1], {'step': 1, 'commit': False})

    def test_partial_writes_no_invented_reasoning_and_bounded_display(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            sdk, _ = self.sdk()
            view = ModelOutputView(directory, sdk, max_rows=2)
            text = json.dumps({'uid': 'partial', 'turn': 0, 'env': {}, 'text': 'hello'})
            path = directory / 'turns_1.jsonl'
            path.write_text(text[:10])
            self.assertEqual(view.rows(), [])
            with path.open('a') as stream:
                stream.write(text[10:] + '\n')
                for n in range(3):
                    stream.write(json.dumps({'uid': str(n), 'turn': 0, 'time': n + 1, 'env': {},
                                             'text': 'x' * 33000}) + '\n')
            rows = view.rows()
            self.assertEqual(len(rows), 2)
            self.assertEqual(len(rows[-1][6]), 32000)
            self.assertTrue(rows[-1][-1])
            self.assertEqual(split_generated_text('no explicit marker'), ('', 'no explicit marker'))

    def test_poller_stops_and_flushes_final_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            sdk, history = self.sdk()
            directory = Path(tmp)
            (directory / 'turns_1.jsonl').write_text('{"uid":"x","turn":0,"env":{},"text":"reply"}\n')
            view = ModelOutputView(directory, sdk)
            view.start(interval=0.01)
            view.close()
            self.assertFalse(view.thread.is_alive())
            self.assertEqual(sdk.run.summary['live/status'], 'stopped')
            self.assertTrue(history)
            self.assertEqual(history[-1][1], {'commit': False})


if __name__ == '__main__':
    unittest.main()
