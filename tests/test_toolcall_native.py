"""Native tool-call parsing for the LLM-LIBERO controller (no dependencies)."""
import unittest

from glimmer_rl.toolcall import parse_tool_call


class NativeToolCalls(unittest.TestCase):
    def test_layouts(self):
        want = ('move_to', {'targets': {'x': 0.1}, 'note': 'n'})
        for text in (
            '<atem:invoke name="move_to"><atem:parameter name="targets">{"x": 0.1}</atem:parameter>'
            '<atem:parameter name="note">n</atem:parameter></atem:invoke>',
            '{"name": "move_to", "arguments": {"targets": {"x": 0.1}, "note": "n"}}',
            'move_to({"targets": {"x": 0.1}, "note": "n"})',
            # What the first smoke run produced once special tokens were stripped.
            'Let\'s try that.\n\nassistant to=userto=move_to{"targets": {"x": 0.1}, "note": "n"}',
        ):
            self.assertEqual(parse_tool_call(text), want, text)
        self.assertEqual(parse_tool_call('give_up()'), ('give_up', {}))

    def test_last_call_wins_and_incomplete_calls_do_not_run(self):
        self.assertEqual(
            parse_tool_call('maybe move_to({"targets": {"x": 9}}) no: move_to({"targets": {"x": 1}})'),
            ('move_to', {'targets': {'x': 1}}))
        for text in ('I will move_to the can, then be done.',
                     'move_to{"targets": {"x": 0.0',
                     '<atem:invoke name="move_to"><atem:parameter name="targets">{"x": 0.1'):
            self.assertIsNone(parse_tool_call(text), text)


if __name__ == '__main__':
    unittest.main()
