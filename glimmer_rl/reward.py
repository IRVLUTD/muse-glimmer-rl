"""
author: May Lynn Espinola
email : maylynnespinola {at} gmail {dot} com
potential-based shaping over sparse, subgoal and dense terms.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import RewardConfig


@dataclass(frozen=True)
class PhysicalState:
    """Everything the reward needs, read from the sim once per call.

    Goal progress is counted in BDDL goal CONDITIONS, not objects: a task
    may impose more than one condition on the same object, and the
    simulator's own predicates are the only authority on what counts as
    done. Nothing here is inferred from the model's claims.
    """

    success: bool                      # LIBERO's own success check
    n_satisfied: int                   # goal conditions currently met
    n_conditions: int                  # goal conditions in total
    holding_target: bool               # grasping an object still to move
    lift_height_m: float               # held object's rise above its rest pose
    reach_distance_m: float | None     # hand -> nearest pending object
    carry_distance_m: float | None     # held object -> its destination

    @property
    def fraction(self) -> float:
        return self.n_satisfied / self.n_conditions if self.n_conditions else 0.0


@dataclass
class RewardParts:
    """Reward decomposition for one call. Logged so a later question like
    'was that update driven by shaping or by success?' is answerable."""

    total: float
    parts: dict = field(default_factory=dict)


def potential(state: PhysicalState, cfg: RewardConfig) -> float:
    """Shaping potential Phi.

    Subgoal and dense terms both live here, so both telescope: with
    gamma = 1 their total over an episode is exactly Phi(end) - Phi(start),
    independent of the path taken. That is what stops a policy from
    farming the same progress by moving back and forth.
    """
    phi = 0.0

    if cfg.use_subgoal:
        phi += cfg.placed_weight * state.n_satisfied
        if state.holding_target:
            phi += cfg.holding_weight
            if state.lift_height_m >= cfg.lift_threshold_m:
                phi += cfg.lifted_weight

    if cfg.use_dense:
        # reach and carry are mutually exclusive: while carrying an
        # object, distance to the next one is not progress.
        for value, weight in (
            (state.reach_distance_m, cfg.reach_weight),
            (state.carry_distance_m, cfg.carry_weight),
        ):
            if value is not None:
                phi -= weight * min(1.0, float(value) / cfg.distance_scale_m)

    return phi


def step_reward(
    prev: PhysicalState,
    curr: PhysicalState,
    cfg: RewardConfig,
    *,
    invalid: bool = False,
    repeated_invalid: bool = False,
) -> RewardParts:
    """Reward for one tool call: prev -> curr.

    Sparse success sits OUTSIDE the potential, because it is the actual
    objective rather than a hint about progress toward it. A model
    calling done() earns nothing here -- only LIBERO's predicate does.
    """
    parts = {
        "success": (1.0 if (cfg.use_sparse and curr.success) else 0.0),
        "shaping": potential(curr, cfg) - potential(prev, cfg),
        "step_cost": -cfg.step_cost,
        "invalid": -cfg.invalid_cost if invalid else 0.0,
        "repeated_invalid": -cfg.repeated_invalid_cost if repeated_invalid else 0.0,
    }
    return RewardParts(total=sum(parts.values()), parts=parts)
