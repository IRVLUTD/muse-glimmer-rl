"""
author: May Lynn Espinola
email : maylynnespinola {at} gmail {dot} com
model call into a tool call
"""

# Imports
from __future__ import annotations

import re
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
