"""
author: May Lynn Espinola
email : maylynnespinola {at} gmail {dot} com
Episode-level environment: observations, tool calls, reward.

This is what the trainer talks to. It owns the prompt and the episode
bookkeeping. Physics lives behind the worker, reward arithmetic lives in
reward.py, parsing lives in toolcall.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import RunConfig
from .reward import PhysicalState, RewardParts, step_reward
from .sim.libero_worker import EmbodimentWorker
from .starts import Start, benchmark_start
from .toolcall import Done, GiveUp, Invalid, MoveTo, ToolCall, parse

# Head adapted from the LLM-LIBERO evaluation protocol's system template
# (inspect_robots_agent.policy._SYSTEM_TEMPLATE) so training sees the same
# interaction contract as the benchmark episodes. The embodiment notes
# are OURS: they describe this repo's action space, which is not the
# upstream tool schema.
_SYSTEM_TEMPLATE = """You are controlling a robot embodiment named {name!r} \
through tool calls. Each observation message gives you the current \
proprioceptive state and camera images. Work toward the user's goal in \
small, deliberate motions; re-check the observation after every motion. \
Respond with exactly one tool call per turn. When the goal is achieved call \
done; if it cannot be achieved call give_up. You have a budget of \
{budget} calls for the whole trial.

Embodiment notes:
- move_to(x, y, z, gripper) commands an ABSOLUTE position in world metres.
  gripper is 0 to open, 1 to close. Orientation is held fixed for you.
- Each call is clipped to {step_m:.2f} m of travel. Crossing the table takes
  several calls; plan an approach rather than one long reach.
- The gripper state you pass is held while the motion plays, so close on
  the call that arrives at the object, not after it.
- done() ends the trial. It does not complete the task: only the
  simulator's own check decides success, so verify in the images first.
- give_up() ends the trial when the task cannot be completed.
- Reply with brief reasoning, then exactly one call on its own line."""


def system_prompt(cfg: RunConfig) -> str:
    return _SYSTEM_TEMPLATE.format(
        name=f"{cfg.task.benchmark}_task{cfg.task.task_id:02d}",
        budget=cfg.task.max_calls,
        step_m=cfg.task.max_step_distance_m,
    )


@dataclass
class Observation:
    """One rung of the conversation: what the model is shown this turn."""

    text: str
    images: list = field(default_factory=list)
    cameras: list = field(default_factory=list)   # one name per image
    invalid_reply: bool = False   # the reply that led here was rejected
    hand_position: np.ndarray | None = None


@dataclass
class StepResult:
    obs: Observation
    reward: float
    parts: dict
    done: bool
    success: bool
    outcome: str | None          # why the episode ended, if it did
    info: dict = field(default_factory=dict)


class RobotEnv:
    """One task, episodes on demand."""

    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self.worker = EmbodimentWorker(cfg.task)
        self.instruction: str = self.worker.language
        self.system_prompt: str = system_prompt(cfg)

        self.start: Start = benchmark_start(cfg.task)
        self._prev: PhysicalState | None = None
        self._calls = 0
        self._last_invalid = False
        self._sim_steps = 0

    def close(self) -> None:
        self.worker.close()

    # -- observations ---------------------------------------------------

    def _observation(self, packet: dict) -> Observation:
        hand = packet["hand"]
        state: PhysicalState = packet["state"]
        text = (
            f"Goal: {self.instruction}\n"
            f"Gripper position: [{hand[0]:.3f}, {hand[1]:.3f}, {hand[2]:.3f}]\n"
            f"Goal conditions met: {state.n_satisfied}/{state.n_conditions}\n"
            f"Calls used: {self._calls}/{self.cfg.task.max_calls}  "
            f"Simulator steps: {packet['sim_steps']}/{self.cfg.task.max_sim_steps}"
        )
        # Object positions are deliberately absent. The policy must
        # localize from the images -- feeding it ground-truth poses would
        # remove the perception problem this work is testing.
        return Observation(text=text, images=list(packet["images"].values()),
                           hand_position=np.asarray(hand, dtype=float).copy())

    # -- lifecycle ------------------------------------------------------

    def reset(self, start: Start | None = None) -> Observation:
        self.start = start or benchmark_start(self.cfg.task)
        packet = self.worker.reset(self.start)
        self._prev = packet["state"]
        self._calls = 0
        self._last_invalid = False
        self._sim_steps = packet["sim_steps"]
        return self._observation(packet)

    def step(self, reply: str, truncated: bool = False) -> StepResult:
        call: ToolCall = (
            Invalid("reply hit the token limit before a tool call", reply[-400:])
            if truncated else parse(reply)
        )
        self._calls += 1

        invalid = isinstance(call, Invalid)
        repeated = invalid and self._last_invalid
        self._last_invalid = invalid

        if isinstance(call, MoveTo):
            packet = self.worker.move_to(
                np.array([call.x, call.y, call.z], dtype=float), call.gripper
            )
        else:
            # done / give_up / invalid consume a call but command no
            # motion. Still advance physics so the next observation is
            # fresh and anything in flight settles.
            packet = self.worker.idle()

        curr: PhysicalState = packet["state"]
        self._sim_steps = packet["sim_steps"]

        reward: RewardParts = step_reward(
            self._prev, curr, self.cfg.reward,
            invalid=invalid, repeated_invalid=repeated,
        )
        self._prev = curr

        outcome = self._outcome(call, curr, packet["truncated"])
        return StepResult(
            obs=self._observation(packet),
            reward=reward.total,
            parts=reward.parts,
            done=outcome is not None,
            success=bool(curr.success),
            outcome=outcome,
            info={
                "call": type(call).__name__,
                "invalid_reason": call.reason if isinstance(call, Invalid) else None,
                "n_satisfied": curr.n_satisfied,
                "holding": curr.holding_target,
                "reach_m": curr.reach_distance_m,
                "carry_m": curr.carry_distance_m,
                "calls": self._calls,
                "sim_steps": self._sim_steps,
            },
        )

    def _outcome(
        self, call: ToolCall, state: PhysicalState, truncated: bool
    ) -> str | None:
        """Why the episode ended, or None to continue.

        Order matters: success is checked first, so an episode that
        succeeds on its final allowed call is recorded as a success
        rather than as a budget exhaustion.
        """
        if state.success:
            return "success"
        if isinstance(call, Done):
            return "declared_done"       # declared, not achieved
        if isinstance(call, GiveUp):
            return "gave_up"
        if truncated or self._sim_steps >= self.cfg.task.max_sim_steps:
            return "sim_budget"
        if self._calls >= self.cfg.task.max_calls:
            return "call_budget"
        return None
