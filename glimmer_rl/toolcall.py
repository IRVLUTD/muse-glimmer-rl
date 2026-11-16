"""
author: May Lynn Espinola
email : maylynnespinola {at} gmail {dot} com
model call into a tool call
"""

# Imports
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass


@dataclass(frozen=True)
class MoveTo:
    x: float
    y: float
    z: float
    gripper: float


@dataclass(frozen=True)
class Done:
    pass


@dataclass(frozen=True)
class GiveUp:
    reason: str = ""


@dataclass(frozen=True)
class Invalid:
    reason: str
    reply: str = ""


ToolCall = MoveTo | Done | GiveUp | Invalid

_NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
_MOVE_RE = re.compile(
    rf"move_to\s*\(\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})"
    rf"(?:\s*,\s*({_NUM}))?\s*\)",
    re.IGNORECASE,
)
_DONE_RE = re.compile(r"\bdone\s*\(\s*\)", re.IGNORECASE)
_GIVEUP_RE = re.compile(r"\bgive_up\s*\(\s*\)", re.IGNORECASE)

# Coordinates outside this are not a tabletop position -- usually the
# model emitting pixel coords, millimetres, or a hallucinated number.
_COORD_LIMIT_M = 10.0


def parse(reply: str) -> ToolCall:
    """Return the LAST well-formed call in the reply.

    Last, not first: the model reasons before it acts, and reasoning
    often contains rehearsed calls ("I could move_to(0.1, 0.2, 0.9),
    but that would collide..."). The final call is the decision.
    """
    if not reply.strip():
        return Invalid("empty reply", reply)

    hits: list[tuple[int, ToolCall]] = []

    for m in _MOVE_RE.finditer(reply):
        try:
            x, y, z = (float(m.group(i)) for i in (1, 2, 3))
            g = float(m.group(4)) if m.group(4) is not None else 0.0
        except (TypeError, ValueError):
            continue
        if not all(abs(v) < _COORD_LIMIT_M for v in (x, y, z)):
            hits.append(
                (
                    m.start(),
                    Invalid("coordinate out of plausible range", m.group(0)),
                )
            )
            continue
        hits.append((m.start(), MoveTo(x, y, z, 1.0 if g >= 0.5 else 0.0)))

    for m in _DONE_RE.finditer(reply):
        hits.append((m.start(), Done()))
    for m in _GIVEUP_RE.finditer(reply):
        hits.append((m.start(), GiveUp()))

    if not hits:
        return Invalid("no recognizable tool call", reply[-400:])

    hits.sort(key=lambda t: t[0])
    return hits[-1][1]


# ----------------------------------------------------------------------
# Native tool calls (the LLM-LIBERO controller)
# ----------------------------------------------------------------------
# Ported from muse-glimmer-ppo, plus the bare `move_to{...}` layout the
# model fell back to in the first smoke run.

ROBOT_TOOLS = ("move_to", "done", "give_up")
_JSON = json.JSONDecoder()
_ATEM_RE = re.compile(r"<atem:invoke\b[^>]*>.*?</atem:invoke>", re.DOTALL)
_NAMED_RE = re.compile(r"\b(move_to|done|give_up)\s*(\(\s*)?")


def _as_call(obj):
    """{"name": ..., "arguments": ...} in any of the common wrappers."""
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("function"), dict):
        obj = obj["function"]
    name = obj.get("name")
    if name not in ROBOT_TOOLS:
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            return None
    return (name, args) if isinstance(args, dict) else None


def parse_tool_call(text: str):
    """(name, arguments) of the LAST complete robot tool call, or None.

    Accepted layouts:
      <atem:invoke name="move_to"><atem:parameter name="targets">{...}</atem:parameter></atem:invoke>
      {"name": "move_to", "arguments": {...}}        (also wrapped in "function")
      move_to({...})     move_to{...}     to=move_to{...}     done()

    Only complete calls count, so a reply cut off mid-call executes
    nothing.
    """
    found = []

    for m in _ATEM_RE.finditer(text):
        try:
            root = ET.fromstring('<root xmlns:atem="urn:atem">' + m.group() + "</root>")
        except ET.ParseError:
            continue
        invoke = root[0]
        name = invoke.get("name")
        if name not in ROBOT_TOOLS:
            continue
        args = {}
        for param in invoke.findall("{urn:atem}parameter"):
            key = param.get("name")
            if key is None:
                continue
            value = "".join(param.itertext())
            try:
                args[key] = json.loads(value)
            except json.JSONDecodeError:
                args[key] = value
        found.append((m.start(), (name, args)))

    i = 0
    while (i := text.find("{", i)) >= 0:
        try:
            obj, end = _JSON.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        call = _as_call(obj)
        if call:
            found.append((i, call))
        i = end

    for m in _NAMED_RE.finditer(text):
        rest = text[m.end():]
        if m.group(2) and rest.startswith(")"):
            found.append((m.start(), (m.group(1), {})))
            continue
        try:
            obj, _ = _JSON.raw_decode(rest)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            found.append((m.start(), (m.group(1), obj)))

    return max(found, key=lambda f: f[0])[1] if found else None
