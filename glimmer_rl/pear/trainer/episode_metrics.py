"""Completed rollout metrics and raw trace uploads for the local PEAR pilot.

Episode files are written before GRPO's group filter. Consequently both the
successful and the all-failed groups remain inspectable. The training reward is
PEAR's binary success score; native simulator rewards are recorded separately.
"""
from collections import Counter
import json
import os
from pathlib import Path
import time

from pear.utils.file_utils import append_line


def append_episode(episode, metadata):
    directory = os.environ.get("PEAR_LOG_DIR")
    if directory:
        Path(directory).mkdir(parents=True, exist_ok=True)
        row = {**metadata, **episode.record(), "prompt_uid": metadata["uid"],
               "training_reward": float(episode.success), "time": time.time()}
        # episode.record's uid is the trajectory id, which joins turns/rewards.
        append_line(str(Path(directory) / f"episodes_{os.getpid()}.jsonl"), json.dumps(row))


def append_rewards(episode, action, result):
    directory = os.environ.get("PEAR_LOG_DIR")
    if directory:
        Path(directory).mkdir(parents=True, exist_ok=True)
        row = {"uid": episode.uid, "env": episode.env_args, "turn": episode.num_chunks,
               "action": action, "native_rewards": [float(r) for r in result["rewards"]],
               "chunk_reward": float(sum(result["rewards"])), "done": bool(result["done"]),
               "success": episode.success, "time": time.time()}
        append_line(str(Path(directory) / f"rewards_{os.getpid()}.jsonl"), json.dumps(row))


class EpisodeMetricReader:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.positions = {}
        self.completed = self.successes = 0

    def read_metrics(self):
        rows = []
        for path in sorted(self.directory.glob("episodes_*.jsonl")):
            with path.open() as stream:
                stream.seek(self.positions.get(str(path), 0))
                while True:
                    offset = stream.tell()
                    line = stream.readline()
                    if not line or not line.endswith("\n"):
                        stream.seek(offset)
                        break
                    rows.append(json.loads(line))
                self.positions[str(path)] = stream.tell()
        if not rows:
            return {}
        rewards = [row["training_reward"] for row in rows]
        self.completed += len(rows)
        self.successes += sum(bool(row["success"]) for row in rows)
        metrics = {"episodes/completed_since_last_log": len(rows), "episodes/completed_total": self.completed,
                   "episodes/reward_mean": sum(rewards) / len(rows), "episodes/reward_min": min(rewards),
                   "episodes/reward_max": max(rewards), "episodes/success_rate_total": self.successes / self.completed,
                   "episodes/native_reward_sum_mean": sum(sum(row["chunk_rewards"]) for row in rows) / len(rows),
                   "episodes/action_chunks_mean": sum(row["num_chunks"] for row in rows) / len(rows),
                   "episodes/simulator_steps_mean": sum(row["executed_steps"] for row in rows) / len(rows)}
        for reason, count in Counter(row["end_reason"] for row in rows).items():
            metrics[f"episodes/end_reason/{reason}"] = count
        return metrics


def log_trace_artifact(run_directory):
    """Upload JSON/JSONL traces, not model tensors, video or credential files."""
    import wandb
    if wandb.run is None:
        return
    run = Path(run_directory)
    paths = []
    for folder in ("sim", "rollouts"):
        paths.extend(path for path in (run / folder).rglob("*")
                     if path.is_file() and path.suffix in (".json", ".jsonl"))
    for name in ("launch.json", "lora-budget.json"):
        if (run / name).is_file():
            paths.append(run / name)
    if paths:
        artifact = wandb.Artifact(f"{wandb.run.id}-rollout-traces", type="rollouts", metadata={
            "reward": "binary task success; native/chunk simulator rewards recorded separately",
            "scope": "all recorded episodes including GRPO-filtered groups; no rendered video"})
        for path in sorted(paths):
            artifact.add_file(str(path), name=str(path.relative_to(run)))
        wandb.run.log_artifact(artifact)
