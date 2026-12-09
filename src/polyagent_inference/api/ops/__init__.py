"""Gateway operations: code this service runs around the engine call (ARCHITECTURE.md section 4.2)."""
from __future__ import annotations

from typing import Callable, Mapping

from ...techniques.quality.script_guard import count_in, ranges_of


def script_count(params: Mapping[str, object], content: str) -> dict:
    """Count the characters of the forbidden scripts in the finished answer."""
    return {"check": "script_count", "count": count_in(content, ranges_of(tuple(params["forbid"])))}


OUTPUT_CHECKS: dict[str, Callable[[Mapping[str, object], str], dict]] = {
    "script_count": script_count,
}
