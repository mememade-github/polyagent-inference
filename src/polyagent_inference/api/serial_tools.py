"""Decode a constrained answer or call only for a request that selected that protocol."""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Iterator
from uuid import uuid4

from ..core.request import Resolution
from ..http import EventStream
from .ops import script_count
from .tool_results import InvalidCall, ToolResults
from .tool_schema import unique_keys


def _decode(text: str, resolution: Resolution) -> dict:
    try:
        value = json.loads(text, object_pairs_hook=unique_keys)
        decoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
        decoded.encode("utf-8")
    except (ValueError, RecursionError):
        raise InvalidCall("invalid serial tool response") from None
    guards = (dict(check.params) for check in resolution.gateway if check.op == "script_count")
    if any(script_count(params, decoded)["count"] for params in guards):
        raise InvalidCall("serial tool response violates script_guard")
    if not isinstance(value, dict):
        raise InvalidCall("expected a serial tool response object")
    if value.keys() == {"answer"} and isinstance(value["answer"], str) and value["answer"].strip():
        return {"content": value["answer"]}
    if value.keys() != {"name", "arguments"} or not isinstance(value["arguments"], dict):
        raise InvalidCall("expected one answer or one call")
    function = {"name": value["name"], "arguments": json.dumps(value["arguments"], ensure_ascii=False)}
    return {"content": None, "tool_calls": [{"id": "call_" + uuid4().hex, "type": "function", "function": function}]}


def _part(choice: dict, key: str) -> dict:
    part = choice.get(key)
    if type(choice.get("index", 0)) is not int or choice.get("index", 0) != 0:
        raise InvalidCall("invalid serial index")
    if not isinstance(part, dict) or part.get("role", "assistant") != "assistant":
        raise InvalidCall("invalid serial choice")
    if any(choice.get(key) is not None for key in ("tool_calls", "function_call")):
        raise InvalidCall("unexpected call outside the serial message")
    if part.get("tool_calls") not in (None, []) or part.get("function_call") is not None or part.get("refusal"):
        raise InvalidCall("unexpected native call or refusal")
    return part


def decode_choice(choices: list, resolution: Resolution) -> dict:
    if len(choices) != 1 or choices[0].get("finish_reason") != "stop":
        raise InvalidCall("expected one complete serial choice")
    part = _part(choices[0], "message")
    if not isinstance(part.get("content"), str):
        raise InvalidCall("missing serial content")
    message = _decode(part["content"], resolution)
    reasoning = {key: part[key] for key in ("reasoning_content", "reasoning") if part.get(key)}
    finish = "tool_calls" if "tool_calls" in message else "stop"
    return {"index": 0, "message": {"role": "assistant", **reasoning, **message}, "finish_reason": finish}


def _append(parts: dict, choice: dict) -> None:
    delta = _part(choice, "delta")
    for key in ("content", "reasoning_content", "reasoning"):
        value = delta.get(key)
        if value is not None and not isinstance(value, str):
            raise InvalidCall("invalid serial fragment")
        parts[key].append(value or "")


def _metadata(result: dict, chunk: dict) -> None:
    if "id" in result and chunk.get("id", result["id"]) != result["id"]:
        raise InvalidCall("inconsistent stream ID")
    if "usage" in result and chunk.get("usage") is not None:
        raise InvalidCall("duplicate usage")
    result.update({k: v for k, v in chunk.items() if k != "choices" and v is not None})


def _collect(stream: EventStream) -> dict:
    parts = defaultdict(list)
    result = {}
    finish = None
    for chunk in stream:
        _metadata(result, chunk)
        choices = chunk.get("choices", [])
        if not choices:
            continue
        if finish is not None or len(choices) != 1:
            raise InvalidCall("unexpected additional serial choice")
        _append(parts, choices[0])
        finish = choices[0].get("finish_reason")
    message = {key: "".join(value) for key, value in parts.items()}
    return {**result, "choices": [{"message": message, "finish_reason": finish}]}


def serial_stream(stream: EventStream, resolution: Resolution, results: ToolResults) -> Iterator[dict]:
    """Hold the entire encoded choice through finish and DONE, then expose only validated fields."""
    chunk = _collect(stream)
    if stream.ending.problem():
        return
    choice = decode_choice(chunk["choices"], resolution)
    results.collect([choice], "message")
    results.check()
    delta = choice.pop("message")
    for call in delta.get("tool_calls", []):
        call["index"] = 0
    yield {**chunk, "choices": [{**choice, "delta": delta}]}
