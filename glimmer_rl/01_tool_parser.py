"""Step 1: let PEAR parse its existing fenced-JSON actions from Muse replies.

Load as `glimmer_rl.01_tool_parser` via VERL_USE_EXTERNAL_MODULES. This module
only registers the parser; actual Muse generation is not yet integrated.
"""
from pear.agent_loop.tool_parser import JsonBlockToolParser
from verl.experimental.agent_loop.tool_parser import ToolParser


@ToolParser.register("muse_glimmer")
class MuseGlimmerToolParser(JsonBlockToolParser):
    """Use PEAR's parser on the whole response without a Qwen think delimiter."""

    THINK_END = None
