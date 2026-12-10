"""The refusal of a request field as written; every reader of the request schema uses it."""
from __future__ import annotations

from ..core.plan import RequestRejected

# Python types by the JSON names an API error uses for them.
JSON_NAMES = {str: "a string", dict: "an object", list: "a list", bool: "a boolean", type(None): "null"}


def reject(param: str, reason: str) -> RequestRejected:
    return RequestRejected("unsupported_field", [f"{param}: {reason}"], param)


def json_names(kinds: tuple[type, ...]) -> str:
    return " or ".join(JSON_NAMES[kind] for kind in kinds)
