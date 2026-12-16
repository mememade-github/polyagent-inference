"""Decode a constrained answer or call only for a request that selected that protocol."""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Iterator
from uuid import uuid4

from ..core.request import Resolution
from ..http import TEXT_FIELDS, EventStream, parse_json
from .ops import script_count
from .tool_results import InvalidCall, ToolResults


def _answer(text: str) -> dict:
    if not text.strip():
        raise InvalidCall("blank serial answer")
    return {"content": text}


def _decode(text: str, resolution: Resolution) -> dict:
    try:
        value = parse_json(text)
        decoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
        decoded.encode("utf-8")
    except (ValueError, RecursionError):
        raise InvalidCall("invalid serial tool response") from None
    guards = (dict(check.params) for check in resolution.gateway if check.op == "script_count")
    if any(script_count(params, decoded)["count"] for params in guards):
        raise InvalidCall("serial tool response violates script_guard")
    if not isinstance(value, dict):
        raise InvalidCall("expected a serial tool response object")
    if value.keys() == {"answer"} and isinstance(value["answer"], str):
        return _answer(value["answer"])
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
    for key in TEXT_FIELDS:
        parts[key].append(delta.get(key) or "")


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
    choice = decode_choice(chunk.pop("choices"), resolution)
    results.collect([choice], "message")
    results.check()
    yield from _events(chunk, choice)


def _events(metadata: dict, choice: dict) -> Iterator[dict]:
    """Keep the finish separate so streaming proxies cannot defer it past the report."""
    usage = metadata.pop("usage", None)
    delta = choice.pop("message")
    for call in delta.get("tool_calls", []):
        call["index"] = 0
    yield {**metadata, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
    yield {**metadata, "choices": [{**choice, "delta": {}}]}
    if usage is not None:
        yield {**metadata, "choices": [], "usage": usage}
