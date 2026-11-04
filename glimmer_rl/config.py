"""
author: May Lynn Espinola
email : maylynnespinola {at} gmail {dot} com
Configuration tree used for RL training
"""

# Imports
from __future__ import annotations
import json
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

@dataclass
class TaskConfig:
    benchmark: str = "libero-10"
    task_id: int = 0
    init_state_id: int = 11
    
    #model limits
    max_calls: int = 80
    max_sim_steps: int = 900
    
    max_step_distance_m: float = 0.1
    sim_steps_per_move: int = 40
    
    camera_names: tuple[str, ...] = ("agentview", "robot0_eye_in_hand")
    image_size: int = 256
    
    
@dataclass
class RewardConfig:
    
    use_sparse: bool = True      # +1 on simulator success
    use_subgoal: bool = True     # discrete milestones (placed/held/lifted)
    use_dense: bool = True       # continuous distance shaping

    # costs
    step_cost: float = 0.005
    invalid_cost: float = 0.05
    repeated_invalid_cost: float = 0.10

    # subgoal terms
    placed_weight: float = 0.50       # per object placed in the basket
    holding_weight: float = 0.20
    lifted_weight: float = 0.10
    lift_threshold_m: float = 0.03

    # dense terms (location-based, subtracted as distance penalties)
    reach_weight: float = 0.10
    carry_weight: float = 0.10
    distance_scale_m: float = 0.30

    def __post_init__(self) -> None:
        if not (self.use_sparse or self.use_subgoal or self.use_dense):
            raise ValueError("at least one reward ingredient must be enabled")
        if self.use_subgoal and self.placed_weight <= (
            self.holding_weight + self.lifted_weight
        ):
            raise ValueError(
                "placed_weight must exceed holding+lifted, or the policy is "
                "rewarded more for holding an object than for placing it"
            )

    @property
    def name(self) -> str:
        """Readable label for run dirs and metrics, e.g. 'sparse+dense'."""
        parts = [
            n for n, on in (
                ("sparse", self.use_sparse),
                ("subgoal", self.use_subgoal),
                ("dense", self.use_dense),
            ) if on
        ]
        return "+".join(parts)