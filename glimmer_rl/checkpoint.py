"""
author: May Lynn Espinola
email : maylynnespinola {at} gmail {dot} com
Save and restore everything needed to continue a run.

A checkpoint that only holds adapter weights cannot be resumed: the
optimizer moments and the RNG state are part of where training is. Save
all four and a resumed run continues; save one and it restarts with a
cold optimizer, which shows up as a visible dip in the curves.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class ResumeState:
    update: int
    metadata: dict


def save(
    directory: str | Path,
    *,
    policy,
    optimizer,
    update: int,
    metadata: dict | None = None,
) -> Path:
    """Write one checkpoint. Never touches the base model cache."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)

    # LoRA adapter only -- the 30B base is unchanged and does not belong
    # in a per-update checkpoint.
    policy.model.save_pretrained(path / "adapter")

    torch.save(
        {
            "value_head": policy.value_head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "update": update,
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": (
                    torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available() else None
                ),
            },
        },
        path / "trainer_state.pt",
    )

    (path / "meta.json").write_text(
        json.dumps({"update": update, **(metadata or {})}, indent=2, sort_keys=True)
    )
    return path


def load(
    directory: str | Path,
    *,
    policy,
    optimizer=None,
    restore_rng: bool = True,
) -> ResumeState:
    """Restore into an already-constructed policy and optimizer.

    The policy must be built from the same config: this loads weights
    into existing modules, it does not reconstruct the model.
    """
    path = Path(directory)
    if not (path / "trainer_state.pt").exists():
        raise FileNotFoundError(f"no trainer_state.pt in {path}")

    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    adapter_dir = path / "adapter"
    weights = adapter_dir / "adapter_model.safetensors"
    if weights.exists():
        set_peft_model_state_dict(policy.model, load_file(str(weights)))
    else:
        set_peft_model_state_dict(
            policy.model,
            torch.load(adapter_dir / "adapter_model.bin", map_location="cpu"),
        )

    # Our own checkpoint contains Python and NumPy RNG objects, not just
    # tensors. Load only trusted checkpoints: pickle can execute code.
    state = torch.load(path / "trainer_state.pt", map_location="cpu", weights_only=False)
    policy.value_head.load_state_dict(state["value_head"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])

    if restore_rng and "rng" in state:
        rng = state["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])

    metadata = {}
    meta_path = path / "meta.json"
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text())

    return ResumeState(update=int(state.get("update", 0)), metadata=metadata)


def latest(run_dir: str | Path) -> Path | None:
    """Most recent checkpoint in a run folder, or None."""
    root = Path(run_dir) / "checkpoints"
    if not root.is_dir():
        return None
    candidates = sorted(
        p for p in root.iterdir()
        if p.is_dir() and (p / "trainer_state.pt").exists()
    )
    return candidates[-1] if candidates else None
