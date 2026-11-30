#!/usr/bin/env python3
"""Prepare Qwen LoRA checkpoint 1 using the original PEAR GRPO runtime.

Defaults: one update; one group of eight trajectories; 8k response budget.
The generic, non-fused head materializes vocabulary logits: begin with this
shorter budget on 48 GiB GPUs, then extend it once execution fits.
Use --compose-only before --execute. Full generation, memory fit and adapter
synchronization must still be validated on the server.
"""
from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    script = Path(__file__).with_name("09_train.py")
    sys.argv = [str(script), "--family", "qwen-lora", "--updates", "1", "--wandb", "--log-weight-space",
                "--group-size", "8", "--batch-groups", "1", "--response-tokens", "8192", *sys.argv[1:]]
    runpy.run_path(str(script), run_name="__main__")
