"""Probes of tool calling, shared by the engines (ARCHITECTURE.md section 12).

Each engine's probe module takes the probes its declarations cite. A call is well-formed when its function name is
known and its arguments parse as a JSON object with that function's required keys. What each probe passes on:

- `tool_calls`: under `auto`, at least one call, every call well-formed, `finish_reason` `tool_calls` and no call
  markup in `content`;
- `tool_choice_required`: at least one call, every call well-formed;
- `tool_choice_function`: at least one call, every call to the named function with arguments that are a JSON object;
- `parallel_tool_calls_false`: one call with `false`, two or more in the `true` control (counts only);
- `tools_with_response_format`: what the release was observed to do with the pair under `auto` (ARCHITECTURE.md
  section 13). Check for schema-bound content without a call, as observed on vLLM (D20).

These are checks of form; none judges whether an argument means what the prompt asked.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Mapping

from .tool_grammar import compose
from .probe import script_grammar, CHAT_PATH, SCHEMA_FORMAT, ProbeResult, ProbeTarget, matches_schema, post_json, shown

TOOL_TOKENS = 1024
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"},
                                                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                   "required": ["city"]}}}
SEARCH = {"type": "function", "function": {
    "name": "search_web", "description": "Search the web.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}
TOOLS = [WEATHER, SEARCH]
REQUIRED_KEYS = {tool["function"]["name"]: tool["function"]["parameters"]["required"] for tool in TOOLS}
ONE_CALL_PROMPT = "What is the weather in Seoul right now? Use the tool."
TWO_CALLS_PROMPT = "What is the weather in Seoul and in Busan right now? Check both cities."
NO_TOOL_PROMPT = "Say hello in one short sentence."
NAMED_CHOICE = {"type": "function", "function": {"name": "get_weather"}}
CALL_MARKUP = "<tool_call>"


def _arguments(call: Mapping[str, object]) -> object:
    try:
        return json.loads(call["function"]["arguments"])
    except (TypeError, ValueError):
        return None


def well_formed(call: Mapping[str, object]) -> bool:
    """A parsed call to a known function whose arguments hold that function's required keys."""
    name = call["function"]["name"]
    arguments = _arguments(call)
    return name in REQUIRED_KEYS and isinstance(arguments, dict) and set(REQUIRED_KEYS[name]) <= set(arguments)


def calls_of(choice: Mapping[str, object]) -> list:
    return list(choice["message"].get("tool_calls") or ())


def described(choice: Mapping[str, object]) -> str:
    calls = [f"{call['function']['name']}({call['function']['arguments']})" for call in calls_of(choice)]
    content = choice["message"].get("content") or ""
    return f"finish {choice.get('finish_reason')}; calls {calls}; content {shown(content)}"


@dataclass(frozen=True)
class ToolProbes:
    model: str

    def _choice(self, target: ProbeTarget, prompt: str, fields: Mapping[str, object]) -> dict:
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                "max_tokens": TOOL_TOKENS, "tools": TOOLS, **fields}
        return post_json(target, CHAT_PATH, body)["choices"][0]

    # tool_calls: under `auto`, a prompt that needs the tool gets a parsed call and no call markup in the content.

    def tool_calls(self, target: ProbeTarget) -> ProbeResult:
        choice = self._choice(target, ONE_CALL_PROMPT, {"tool_choice": "auto"})
        calls = calls_of(choice)
        parsed = bool(calls) and all(map(well_formed, calls)) and choice.get("finish_reason") == "tool_calls"
        clean = CALL_MARKUP not in (choice["message"].get("content") or "")
        return ProbeResult("tool_calls", parsed and clean, described(choice))

    # tool_choice_required / tool_choice_function: a prompt that needs no tool still gets a parsed call.

    def tool_choice_required(self, target: ProbeTarget) -> ProbeResult:
        choice = self._choice(target, NO_TOOL_PROMPT, {"tool_choice": "required"})
        calls = calls_of(choice)
        return ProbeResult("tool_choice_required", bool(calls) and all(map(well_formed, calls)), described(choice))

    def tool_choice_function(self, target: ProbeTarget) -> ProbeResult:
        choice = self._choice(target, NO_TOOL_PROMPT, {"tool_choice": NAMED_CHOICE})
        calls = calls_of(choice)
        named = [call for call in calls if call["function"]["name"] == NAMED_CHOICE["function"]["name"]]
        passed = bool(calls) and named == calls and all(isinstance(_arguments(call), dict) for call in calls)
        return ProbeResult("tool_choice_function", passed, described(choice))

    # parallel_tool_calls_false: a prompt that gets two calls by default gets one with the switch off.

    def parallel_tool_calls_false(self, target: ProbeTarget) -> ProbeResult:
        single = self._choice(target, TWO_CALLS_PROMPT, {"tools": [WEATHER], "parallel_tool_calls": False})
        control = self._choice(target, TWO_CALLS_PROMPT, {"tools": [WEATHER], "parallel_tool_calls": True})
        passed = len(calls_of(single)) == 1 and len(calls_of(control)) >= 2
        observation = f"false: {described(single)}; true (control): {described(control)}"
        return ProbeResult("parallel_tool_calls_false", passed, observation)

    def tools_with_response_format(self, target: ProbeTarget) -> ProbeResult:
        choice = self._choice(target, ONE_CALL_PROMPT, {"tool_choice": "auto", "response_format": SCHEMA_FORMAT})
        constrained = not calls_of(choice) and matches_schema(choice["message"].get("content") or "")
        return ProbeResult("tools_with_response_format", constrained, described(choice))

def _serial_body(model: str, slot: str, choice: str) -> dict:
    fields = {"path": {"type": "string", "pattern": r"^/memories/[a-zA-Z0-9_-]{1,64}\.txt$"},
              "version": {"type": "integer", "minimum": 1, "maximum": 2147483647}}
    schema = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    function = {"name": "read_document", "strict": True, "parameters": schema}
    body = {"model": model, "tools": [{"type": "function", "function": function}], "parallel_tool_calls": False,
            "tool_choice": choice, "messages": [], "temperature": 0, "reasoning_effort": "none", "max_tokens": 256}
    output = body if slot == "grammar" else body.setdefault(slot, {"type": "grammar"})
    output["grammar"] = script_grammar()
    compose(body, output)
    return body


def probe_serial(target: ProbeTarget, model: str, slot: str) -> ProbeResult:
    """Exercise the answer and call alternatives, then the call-only grammar."""
    body = _serial_body(model, slot, "auto")
    prompt = "Call read_document for /memories/demo.txt at version 3."
    call = _serial_value(target, body, prompt)
    text = _serial_value(target, body, "Answer with just OK without tools.")
    required = _serial_value(target, _serial_body(model, slot, "required"), prompt)
    exact = call == {"name": "read_document", "arguments": {"path": "/memories/demo.txt", "version": 3}}
    direct = text.keys() == {"answer"} and isinstance(text["answer"], str) and bool(text["answer"].strip())
    observed = f"exact call={exact}, direct answer={direct}, required matched={required == call}"
    return ProbeResult("serial_grammar", exact and direct and required == call, observed)


def _serial_value(target: ProbeTarget, body: dict, prompt: str) -> dict:
    messages = [*body["messages"], {"role": "user", "content": prompt}]
    choice, = post_json(target, CHAT_PATH, {**body, "messages": messages})["choices"]
    value = json.loads(choice["message"]["content"])
    if choice["finish_reason"] != "stop" or not isinstance(value, dict):
        raise ValueError("incomplete serial response")
    return value
