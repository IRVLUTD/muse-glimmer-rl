"""RL wrapper around the installed LLM-LIBERO Episode and movement toolset.

Requires the server's llm-agent-memory and muse-glimmer-ppo installations.
The latter supplies the original LIBERO worker with reward-state probes.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from .libero_env import Observation, StepResult
from .reward import PhysicalState, step_reward
from .toolcall import parse_tool_call


def state_from_progress(progress, *, success, lift_threshold):
    goals = progress.get('goals', [])
    satisfied = progress.get('satisfied', [])
    if len(goals) != len(satisfied):
        raise ValueError('Inconsistent upstream goal and predicate counts')
    if not goals:
        raise ValueError('Upstream worker did not provide goal predicates')
    pending = {str(goal).split()[1] for goal, ok in zip(goals, satisfied)
               if not ok and len(str(goal).split()) == 3}
    held = pending.intersection(progress.get('grasped_objects_of_interest', []))
    lifted = held.intersection(progress.get('lifted_objects_of_interest', []))
    return PhysicalState(success=success, n_satisfied=sum(bool(x) for x in satisfied),
                         n_conditions=len(satisfied), holding_target=bool(held),
                         lift_height_m=lift_threshold if lifted else 0.0,
                         reach_distance_m=progress.get('reach_m'),
                         carry_distance_m=progress.get('carry_m'))


class UpstreamRobotEnv:
    def __init__(self, cfg):
        from llm_agent_memory.episode import Episode
        from llm_agent_memory.protocol import system_prompt
        from glimmer_ppo.sim.paper_embodiment import RewardLiberoEmbodiment

        if cfg.task.benchmark != 'libero_10':
            raise ValueError('The upstream LLM-LIBERO adapter supports libero_10 only')
        self.cfg = cfg
        self._Episode = Episode
        self._embodiment_class = RewardLiberoEmbodiment
        self._parse = parse_tool_call
        self.episode = None
        self.robot = None
        self._prev = None
        self._last_invalid = False
        root = Path(cfg.run_dir) / 'upstream_episodes'
        used = [int(p.name.removeprefix('episode_')) for p in root.glob('episode_*')
                if p.is_dir() and p.name.removeprefix('episode_').isdigit()]
        self._episode_index = max(used, default=-1) + 1
        self._new_episode()
        # The paper's exact system prompt. The tool schemas go to the chat
        # template as native tools (policy.py), as they went to the API in
        # LLM-LIBERO, instead of being pasted into the prompt as text.
        self.system_prompt = system_prompt(cfg.task.task_id, cfg.task.max_calls)
        self.tools = self.episode.tool_schemas()

    def _new_episode(self):
        def factory(task_id, run_dir):
            self.robot = self._embodiment_class(task_id=task_id, output_dir=run_dir)
            return self.robot
        path = Path(self.cfg.run_dir) / 'upstream_episodes' / f'episode_{self._episode_index:05d}'
        self._episode_index += 1
        self.episode = self._Episode(self.cfg.task.task_id, self.cfg.task.init_state_id,
                                     path, factory=factory,
                                     max_calls=self.cfg.task.max_calls,
                                     max_steps=self.cfg.task.max_sim_steps)

    def close(self):
        if self.episode is not None:
            self.episode.close()

    @staticmethod
    def _observation(reply):
        frames = [np.asarray(Image.open(io.BytesIO(frame.png)).convert('RGB')).copy()
                  for frame in reply.frames]
        return Observation(text=reply.text, images=frames,
                           cameras=[frame.camera for frame in reply.frames])

    def reset(self, start=None):
        if start is not None and (start.sim_state is not None or start.init_state != self.cfg.task.init_state_id
                                  or start.task_id != self.cfg.task.task_id):
            raise ValueError('The upstream adapter uses the configured benchmark start only')
        if self._prev is not None:
            self.close()
            self._new_episode()
        reply = self.episode.start()
        self._prev = state_from_progress(self.robot.progress, success=self.episode.success,
                                         lift_threshold=self.cfg.reward.lift_threshold_m)
        self._last_invalid = False
        return self._observation(reply)

    def step(self, text, truncated=False):
        # A reply cut off at the token limit never executes, even if a
        # complete call appears somewhere in its reasoning.
        parsed = None if truncated else self._parse(text)
        name, arguments = parsed if parsed else ('invalid_reply', {})
        reply = self.episode.call(name, arguments)
        invalid = reply.text.startswith('error:')
        if parsed is None:
            # Episode reports "unknown tool 'invalid_reply'", which made
            # the model unsure whether it had moved. Say what happened.
            why = ('your reply hit the length limit before a tool call'
                   if truncated else 'your reply contained no complete tool call')
            rest = reply.text.partition('\n')[2]
            reply = type(reply)(f'error: {why}. The robot did not move. Think briefly, '
                                'then respond with exactly one tool call.'
                                + ('\n' + rest if rest else ''), reply.frames, reply.over)
        curr = state_from_progress(self.robot.progress, success=self.episode.success,
                                   lift_threshold=self.cfg.reward.lift_threshold_m)
        reward = step_reward(self._prev, curr, self.cfg.reward, invalid=invalid,
                             repeated_invalid=invalid and self._last_invalid)
        self._last_invalid = invalid
        self._prev = curr
        obs = self._observation(reply)
        obs.invalid_reply = parsed is None
        return StepResult(obs=obs, reward=reward.total, parts=reward.parts,
                          done=self.episode.over, success=self.episode.success,
                          outcome=self.episode.outcome,
                          info={'call': name, 'arguments': arguments, 'truncated': bool(truncated),
                                'invalid_reason': reply.text if invalid else None,
                                'n_satisfied': curr.n_satisfied, 'holding': curr.holding_target,
                                'reach_m': curr.reach_distance_m, 'carry_m': curr.carry_distance_m,
                                'calls': self.episode.calls, 'sim_steps': self.episode.steps})
