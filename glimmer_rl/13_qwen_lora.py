#!/usr/bin/env python3
"""Prepare Qwen LoRA checkpoint 1 using the original PEAR GRPO runtime.

Defaults: one update; one group of four trajectories; PEAR's 160k stage-one
episode budget. The actor uses the chunked PEAR head and sequence parallelism;
four admitted trajectories share one active decode slot to limit rollout memory.
Use --compose-only before --execute. Full generation, memory fit and adapter
synchronization must still be validated on the server.
"""
from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    script = Path(__file__).with_name("09_train.py")
    sys.argv = [str(script), "--family", "qwen-lora", "--updates", "1", "--wandb", "--log-weight-space",
                "--group-size", "4", "--batch-groups", "1", "--response-tokens", "160000",
                "--sequence-parallel", "2", *sys.argv[1:]]
    runpy.run_path(str(script), run_name="__main__")
