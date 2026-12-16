"""Check the caller's tool choice on every response and the arguments of strict functions."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterator

from ..core.plan import RequestRejected
from ..core.primitives import TokenMask, ToolCalls
from ..core.request import Resolution
from ..engines.tool_grammar import selected
from ..http import EventStream
from .ops import script_count
from .tool_schema import literals, valid_arguments


class InvalidCall(Exception):
    """The engine violated the tool request. Never include the generated arguments in diagnostics."""


def checked_tools(resolution: Resolution) -> ToolCalls:
    primitives = resolution.primitives()
    tools = next((p for p in primitives if isinstance(p, ToolCalls)), None)
    if tools is None:
        return ToolCalls((), "none")
    if not tools.acts() or not tools.strict_names():
        return tools
    if selected(resolution.lowerings()) or any(isinstance(p, TokenMask) for p in primitives):
        _check_literals(tools, resolution)
    return tools


def _check_literals(tools: ToolCalls, resolution: Resolution) -> None:
    """A switched-off guard still counts letters, so only check an active guard."""
    schemas = [tool["function"]["parameters"] for tool in tools.tools if tool["function"].get("strict")]
    fixed = [*tools.strict_names(), *(text for schema in schemas for text in literals(schema))]
    if selected(resolution.lowerings()):
        fixed.append("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
    guards = [dict(check.params) for check in resolution.gateway if check.op == "script_count"]
    if any(script_count(params, text)["count"] for params in guards for text in fixed):
        raise RequestRejected("unrealizable", ["strict tool names, keys or enum values conflict with script_guard"],
                              "tools")


@dataclass
class Call:
    identifier: str = ""
    name: str = ""
    arguments: list[str] = field(default_factory=list)

    def append(self, part: dict) -> None:
        function = part.get("function", {})
        if not isinstance(function, dict) or part.get("type") not in (None, "function"):
            raise InvalidCall("invalid function call")
        self.identifier += _text(part, "id")
        self.name += _text(function, "name")
        if function.get("arguments") is not None:
            self.arguments.append(_text(function, "arguments"))

    def check(self, functions: dict) -> None:
        if not self.identifier or self.name not in functions:
            raise InvalidCall("missing call ID or unexpected function")
        if not self.arguments:
            raise InvalidCall("missing function arguments")
        function = functions[self.name]
        if function.get("strict") and not valid_arguments(function["parameters"], "".join(self.arguments)):
            raise InvalidCall("arguments do not match the strict tool schema")


def _text(part: dict, key: str) -> str:
    value = part.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise InvalidCall("invalid tool call fragment")
    return value


def _index(value: object) -> int:
    if type(value) is not int or value < 0:
        raise InvalidCall("invalid choice or tool call index")
    return value


@dataclass
class Choice:
    calls: dict[int, Call] = field(default_factory=dict)
    finish: str | None = None

    def take(self, choice: dict, key: str) -> None:
        message = choice.get(key)
        if self.finish is not None or not isinstance(message, dict):
            raise InvalidCall("missing message or data after finish")
        if message.get("function_call") is not None:
            raise InvalidCall("unexpected legacy function call")
        parts = message.get("tool_calls")
        if parts is not None and not isinstance(parts, list):
            raise InvalidCall("invalid tool call list")
        for position, part in enumerate(parts or ()):
            self._append(part, position if key == "message" else None)
        self.finish = choice.get("finish_reason")
        if key == "message" and self.finish is None:
            raise InvalidCall("missing finish reason")

    def _append(self, part: dict, position: int | None) -> None:
        if not isinstance(part, dict) or (position is not None and part.get("type") != "function"):
            raise InvalidCall("invalid tool call")
        index = _index(part.get("index", position))
        if position is not None and index != position:
            raise InvalidCall("misordered tool call")
        self.calls.setdefault(index, Call()).append(part)

    def check(self, tools: ToolCalls) -> None:
        if not self.calls and tools.choice_kind() in ("auto", "none") and self.finish in ("stop", "length"):
            return
        if not tools.acts():
            raise InvalidCall("expected a text answer with tool_choice none")
        if not self.calls or self.finish not in ("stop", "tool_calls"):
            raise InvalidCall("incomplete or missing tool call")
        if tools.parallel is False and len(self.calls) > 1:
            raise InvalidCall("unexpected parallel tool calls")
        if set(self.calls) != set(range(len(self.calls))):
            raise InvalidCall("missing tool call index")
        if len({c.identifier for c in self.calls.values()}) != len(self.calls):
            raise InvalidCall("repeated call ID")
        functions = _offered(tools)
        for call in self.calls.values():
            call.check(functions)


def _offered(tools: ToolCalls) -> dict:
    functions = {tool["function"]["name"]: tool["function"] for tool in tools.tools}
    if tools.choice_kind() == "function":
        name = tools.choice["function"]["name"]
        return {name: functions[name]}
    return functions


class ToolResults:
    def __init__(self, tools: ToolCalls):
        self.tools = tools
        self.choices: dict[int, Choice] = defaultdict(Choice)

    def collect(self, choices: list, key: str) -> None:
        for choice in choices:
            self.choices[_index(choice.get("index", 0))].take(choice, key)

    def check(self) -> None:
        if not self.choices:
            raise InvalidCall("empty response")
        for choice in self.choices.values():
            choice.check(self.tools)

    def checked_stream(self, stream: EventStream) -> Iterator[dict]:
        """Pass text immediately. Hold calls and finish events in wire order until the stream is complete."""
        pending = []
        for chunk in stream:
            yield from self._route(chunk, pending)
        if stream.ending.problem() is None:
            self.check()
            yield from pending

    def _route(self, chunk: dict, pending: list) -> Iterator[dict]:
        self.collect(chunk.get("choices", []), "delta")
        if any(choice.calls or choice.finish for choice in self.choices.values()):
            pending.append(chunk)
            return
        yield chunk
