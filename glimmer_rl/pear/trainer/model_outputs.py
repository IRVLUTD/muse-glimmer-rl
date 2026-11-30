"""Readable generated text in W&B without changing the trainer's history step.

The live summary is refreshed after completed generations. Training-step tables
use commit=False so the native veRL metrics share the same history step. Full,
untruncated text remains in the uploaded rollout artifacts.
"""
from collections import OrderedDict
import json
from pathlib import Path
import threading
import time

from pear.utils.logging_utils import get_logger

logger = get_logger(__name__)


def split_generated_text(text):
    """Only separate reasoning when the model emitted an explicit delimiter."""
    if '</think>' not in text:
        return '', text
    reasoning, _, output = text.rpartition('</think>')
    return reasoning.lstrip().removeprefix('<think>').strip(), output.strip()


class ModelOutputView:
    COLUMNS = ['episode_uid', 'suite', 'task_id', 'initial_state', 'decision', 'reasoning',
               'model_output', 'tool_action', 'chunk_reward', 'episode_success', 'text_truncated']
    MAX_TEXT_CHARS = 32000

    def __init__(self, directory, wandb_module, max_rows=200):
        self.directory = Path(directory)
        self.wandb = wandb_module
        self.max_rows = max_rows
        self.positions = {}
        self.turns = OrderedDict()
        self.rewards, self.episodes = {}, {}
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = None
        self.started = time.monotonic()
        self.logged_turns = set()

    def _read(self, pattern):
        rows = []
        for path in sorted(self.directory.glob(pattern)):
            with path.open() as stream:
                stream.seek(self.positions.get(str(path), 0))
                while True:
                    offset = stream.tell()
                    line = stream.readline()
                    if not line or not line.endswith('\n'):
                        stream.seek(offset)
                        break
                    rows.append(json.loads(line))
                self.positions[str(path)] = stream.tell()
        return rows

    def _refresh(self):
        for row in self._read('turns_*.jsonl'):
            # A turn is recorded before execution; rewards after it, at +1.
            key = (row['uid'], int(row['turn']) + 1)
            self.turns[key] = row
        self.turns = OrderedDict(sorted(self.turns.items(), key=lambda pair: pair[1].get('time', 0)))
        while len(self.turns) > self.max_rows:
            self.turns.popitem(last=False)
        for row in self._read('rewards_*.jsonl'):
            self.rewards[(row['uid'], int(row['turn']))] = row
        for row in self._read('episodes_*.jsonl'):
            self.episodes[row['uid']] = row
        # Bound retained joins too; unfinished/future replies can arrive after
        # their action records, so retain up to 2x the view's row count.
        if len(self.rewards) > self.max_rows * 2:
            keys = sorted(self.rewards, key=lambda key: self.rewards[key].get('time', 0))
            for key in keys[:len(keys) - self.max_rows * 2]:
                self.rewards.pop(key)
        if len(self.episodes) > self.max_rows * 2:
            keys = sorted(self.episodes, key=lambda key: self.episodes[key].get('time', 0))
            for key in keys[:len(keys) - self.max_rows * 2]:
                self.episodes.pop(key)

    def rows(self):
        with self.lock:
            self._refresh()
            rows = []
            for key, turn in self.turns.items():
                reasoning, output = split_generated_text(turn['text'])
                reward = self.rewards.get(key, {})
                episode = self.episodes.get(key[0], {})
                env = turn['env']
                rows.append([key[0], env.get('suite'), env.get('task_id'), env.get('trial_id'), key[1],
                             reasoning[:self.MAX_TEXT_CHARS], output[:self.MAX_TEXT_CHARS],
                             json.dumps(reward['action']) if 'action' in reward else None,
                             reward.get('chunk_reward'), episode.get('success'),
                             max(len(reasoning), len(output)) > self.MAX_TEXT_CHARS])
            return rows

    def publish_summary(self):
        rows = self.rows()
        if self.wandb.run is None:
            return
        write_logs = getattr(self.wandb.run, 'write_logs', None)
        if callable(write_logs):
            for values in rows:
                row = dict(zip(self.COLUMNS, values))
                key = (row['episode_uid'], row['decision'])
                if key not in self.logged_turns:
                    write_logs(f"\n[model episode={key[0]} decision={key[1]}]\n"
                               f"Generated reasoning (explicit markers only):\n{row['reasoning']}\n"
                               f"Model output:\n{row['model_output']}\n")
                    self.logged_turns.add(key)
            if len(self.logged_turns) > self.max_rows * 2:
                self.logged_turns = {(row[0], row[4]) for row in rows}
        summary = {'live/elapsed_seconds': time.monotonic() - self.started,
                   'live/status': 'generating_rollouts' if rows else 'waiting_for_first_reply'}
        if rows:
            row = dict(zip(self.COLUMNS, rows[-1]))
            summary.update({f'live/{key}': value for key, value in row.items() if value is not None})
        # Summary updates do not advance W&B's history step or discard the
        # trainer's explicit step=1,2,... metric records.
        self.wandb.run.summary.update(summary)

    def log_table(self, step=None):
        rows = self.rows()
        if rows and self.wandb.run is not None:
            kwargs = {'commit': False}
            if step is not None:
                kwargs['step'] = step
            self.wandb.log({'outputs/model_replies': self.wandb.Table(columns=self.COLUMNS, data=rows)}, **kwargs)

    def start(self, interval=5):
        def poll():
            while not self.stop_event.is_set():
                try:
                    self.publish_summary()
                except Exception as exc:
                    logger.warning('live model-output summary failed: %r', exc)
                self.stop_event.wait(interval)
        self.thread = threading.Thread(target=poll, name='model-output-summary', daemon=True)
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=10)
        self.publish_summary()
        if self.wandb.run is not None:
            self.wandb.run.summary.update({'live/status': 'stopped'})
        self.log_table()
