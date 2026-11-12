"""Regression checks for reward signs, components, and telescoping."""
import unittest
from dataclasses import replace

from glimmer_rl.config import RewardConfig
from glimmer_rl.reward import PhysicalState, potential, step_reward


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.cfg = RewardConfig()
        self.start = PhysicalState(False, 0, 2, False, 0.0, 0.3, None)

    def test_costs_and_success(self):
        same = step_reward(self.start, self.start, self.cfg)
        invalid = step_reward(self.start, self.start, self.cfg, invalid=True)
        repeated = step_reward(self.start, self.start, self.cfg, invalid=True, repeated_invalid=True)
        success = step_reward(self.start, replace(self.start, success=True), self.cfg)
        for actual, expected in ((same.total, -.005), (invalid.total, -.055),
                                 (repeated.total, -.155), (success.total, .995)):
            self.assertAlmostEqual(actual, expected)

    def test_progress_and_reversal(self):
        closer = replace(self.start, reach_distance_m=.15)
        held = replace(closer, holding_target=True, lift_height_m=.04,
                       reach_distance_m=None, carry_distance_m=.2)
        placed = replace(self.start, n_satisfied=1)
        self.assertGreater(step_reward(self.start, closer, self.cfg).parts['shaping'], 0)
        self.assertGreater(step_reward(self.start, placed, self.cfg).parts['shaping'], 0)
        states = [self.start, closer, held, closer, self.start]
        shaping = sum(step_reward(a, b, self.cfg).parts['shaping'] for a, b in zip(states, states[1:]))
        self.assertAlmostEqual(shaping, potential(states[-1], self.cfg) - potential(states[0], self.cfg))


if __name__ == '__main__':
    unittest.main()
