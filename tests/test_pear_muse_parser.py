"""Exercise the adapter against PEAR's real parser with mocked veRL types."""
import asyncio
import importlib
import json
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class ParserTest(unittest.TestCase):
    def test_fenced_json_and_invalid_reply(self):
        class ToolParser:
            registry = {}

            def __init__(self, tokenizer):
                self.tokenizer = tokenizer

            @classmethod
            def register(cls, name):
                def register(subclass):
                    cls.registry[name] = subclass
                    return subclass
                return register

        class FunctionCall:
            def __init__(self, name, arguments):
                self.name, self.arguments = name, arguments

        parser = types.ModuleType("verl.experimental.agent_loop.tool_parser")
        parser.ToolParser, parser.FunctionCall = ToolParser, FunctionCall
        schemas = types.ModuleType("verl.tools.schemas")
        schemas.OpenAIFunctionToolSchema = object
        ray = types.ModuleType("verl.utils.ray_utils")
        ray.get_event_loop = asyncio.get_running_loop
        modules = {}
        for name in ("verl", "verl.experimental", "verl.experimental.agent_loop", "verl.tools", "verl.utils"):
            modules[name] = types.ModuleType(name)
            modules[name].__path__ = []
        modules.update({parser.__name__: parser, schemas.__name__: schemas, ray.__name__: ray})
        pear_dir = Path(__file__).resolve().parents[1]
        with patch.dict(sys.modules, modules), patch.object(sys, "path", [str(pear_dir), *sys.path]):
            for name in ("pear.agent_loop.tool_parser", "glimmer_rl.01_tool_parser"):
                sys.modules.pop(name, None)
            module = importlib.import_module("glimmer_rl.01_tool_parser")
            self.assertIs(ToolParser.registry["muse_glimmer"], module.MuseGlimmerToolParser)
            tokenizer = SimpleNamespace(decode=lambda _: 'reasoning\n```json\n{"arm": {"x": 1}}\n```')
            instance = module.MuseGlimmerToolParser(tokenizer)
            tools = [SimpleNamespace(function=SimpleNamespace(name="environment"))]
            _, calls = asyncio.run(instance.extract_tool_calls([1], tools))
            self.assertEqual(json.loads(calls[0].arguments), {"arm": {"x": 1}})
            tokenizer.decode = lambda _: "no action"
            _, calls = asyncio.run(instance.extract_tool_calls([1], tools))
            self.assertEqual(calls, [])
            for name in ("pear.agent_loop.tool_parser", "glimmer_rl.01_tool_parser"):
                sys.modules.pop(name, None)


if __name__ == "__main__":
    unittest.main()
