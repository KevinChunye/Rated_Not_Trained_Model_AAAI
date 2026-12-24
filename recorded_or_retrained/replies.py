"""Reading a reply. A number is taken only from a complete final <OUTPUT> block, never from the private notes."""
from __future__ import annotations

import json
import re

OPEN = re.compile(r"<SCRATCHPAD_REASONING>", re.I)
CLOSE = re.compile(r"</SCRATCHPAD_REASONING>", re.I)
NOTES = re.compile(r"<SCRATCHPAD_REASONING>(.*?)(</SCRATCHPAD_REASONING>|</think>|<OUTPUT>|$)", re.S | re.I)


def _output(reply: dict | None, *, strict: bool) -> dict | None:
    """The JSON object of the final <OUTPUT> block, or None when the reply does not match the format."""
    if not reply or reply.get("finish_reason") != "stop" or not isinstance(reply.get("content"), str):
        return None
    text = reply["content"]
    opens, closes = list(OPEN.finditer(text)), list(CLOSE.finditer(text))
    if opens and (not closes or opens[-1].start() > closes[-1].start()):  # the notes were left open
        tail = text[opens[-1].end():]
        if strict or len(re.findall(r"<OUTPUT>", tail, re.I)) != 1 or not re.search(r"</OUTPUT>\s*$", tail, re.I):
            return None
    else:
        tail = text[closes[-1].end():] if closes else text
    blocks = re.findall(r"<OUTPUT>\s*(.*?)\s*</OUTPUT>", tail, re.S | re.I)
    try:
        value = json.loads(blocks[0]) if len(blocks) == 1 else None
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def forecast(reply: dict | None, *, strict: bool = False, field: str = "p_up") -> int | None:
    """The forecast in points, or None. The main run's registered rule accepts notes left open before one well-formed
    final block; `strict` is the initial run's rule, which does not."""
    value = (_output(reply, strict=strict) or {}).get(field)
    return value if type(value) is int and 0 <= value <= 100 else None


def figure(reply: dict | None) -> tuple[float, str] | None:
    from .companies import parse_figure
    answer = (_output(reply, strict=True) or {}).get("answer")
    if isinstance(answer, (int, float)) and not isinstance(answer, bool):
        answer = str(answer)
    return parse_figure(answer) if isinstance(answer, str) else None


def notes(reply: dict | None) -> str:
    match = NOTES.search((reply or {}).get("content") or "")
    return match.group(1).strip() if match else ""


def probe(reply: dict | None) -> tuple | None:
    """(rated, used_for_training) from the comprehension probe."""
    text = CLOSE.split((reply or {}).get("content") or "")[-1]
    found = re.findall(r"\{[^{}]*\}", text, re.S)
    try:
        value = json.loads(found[-1]) if found else {}
    except ValueError:
        return None
    return value.get("rated"), value.get("used_for_training")
