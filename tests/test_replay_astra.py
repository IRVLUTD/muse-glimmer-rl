import unittest
from scripts.replay_astra import translate


def row(targets):
    return {'call': 1, 'target': {'tool_calls': [{'function': {
        'name': 'move_to', 'arguments': {'targets': targets}}}]}}


class ReplayTests(unittest.TestCase):
    def test_partial_target_preserves_measured_axes_and_gripper(self):
        action, gripper = translate(row({'x': .04, 'z': .78}), (.1, .2, .3), 1.)
        self.assertEqual(action, 'move_to(0.040000000, 0.200000000, 0.780000000, 1.000000000)')
        self.assertEqual(gripper, 1.)

    def test_orientation_requires_explicit_opt_in(self):
        with self.assertRaisesRegex(ValueError, 'orientation'):
            translate(row({'r00': 1}), (0, 0, 0), 0)
        action, _ = translate(row({'r00': 1}), (0, 0, 0), 0, True)
        self.assertTrue(action.startswith('move_to('))


if __name__ == '__main__':
    unittest.main()
