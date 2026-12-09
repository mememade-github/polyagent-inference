"""Gateway operations: code this service runs around the engine call (ARCHITECTURE.md section 4.2)."""
from __future__ import annotations

from typing import Callable, Mapping

from ...techniques.quality.script_guard import count_in, guarded_letters


def script_count(params: Mapping[str, object], content: str) -> dict:
    """Count the letters script_guard bans in the finished answer."""
    letters = guarded_letters(tuple(params.get("forbid", ())), tuple(params.get("allow", ())))
    return {"check": "script_count", "count": count_in(content, letters.banned)}


OUTPUT_CHECKS: dict[str, Callable[[Mapping[str, object], str], dict]] = {
    "script_count": script_count,
}
