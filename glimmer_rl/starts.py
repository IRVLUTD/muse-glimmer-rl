"""
author: May Lynn Espinola
email : maylynnespinola {at} gmail {dot} com
Where an episode begins.

Two kinds of start:
  * benchmark -- one of LIBERO's own initial states for the task.
  * demo      -- a flattened MuJoCo state saved from a human demo, used
to start partway through (the reverse curriculum).

Only benchmark starts are used today. The demo path is here so adding
the curriculum later is a change in this file, not in the env, the
worker and the embodiment at once.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import TaskConfig


@dataclass(frozen=True)
class Start:
    """A reproducible place to begin an episode."""

    suite: str
    task_id: int
    init_state: int

    # A flattened MuJoCo state from a demo. When present it overrides
    # init_state entirely: the sim is restored to this exact moment.
    sim_state: np.ndarray | None = None

    # Gripper command held while the sim settles after restore. Demo
    # states captured mid-carry must settle CLOSED (+1) or the hand
    # opens and the object drops before the episode starts.
    settle_gripper: float = -1.0

    # Short name for run folders and logs, e.g. "init11" or "release2".
    label: str = ""

    def __post_init__(self) -> None:
        if not self.label:
            object.__setattr__(
                self,
                "label",
                f"init{self.init_state}" if self.sim_state is None else "demo",
            )

    @property
    def is_demo(self) -> bool:
        return self.sim_state is not None


def benchmark_start(cfg: TaskConfig) -> Start:
    """The single fixed initial state this repo currently trains from."""
    return Start(
        suite=cfg.benchmark,
        task_id=cfg.task_id,
        init_state=cfg.init_state_id,
    )


def load_demo_starts(path: str | Path, cfg: TaskConfig) -> list[Start]:
    """Demo states saved by a future extract_start_states.py.

    Expects an .npz with 'states' (N x D), and optionally 'grippers' (N)
    and 'labels' (N). Unused today -- kept so the format is decided
    once, in writing, rather than improvised later.
    """
    data = np.load(Path(path), allow_pickle=False)
    states = np.asarray(data["states"], dtype=float)
    grippers = data["grippers"] if "grippers" in data else np.full(len(states), -1.0)
    labels = data["labels"] if "labels" in data else [""] * len(states)

    return [
        Start(
            suite=cfg.benchmark,
            task_id=cfg.task_id,
            init_state=cfg.init_state_id,
            sim_state=states[i],
            settle_gripper=float(grippers[i]),
            label=str(labels[i]) or f"demo{i}",
        )
        for i in range(len(states))
    ]