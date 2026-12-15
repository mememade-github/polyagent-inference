"""The closed schema of the tool fields and of the calls an assistant message carries (ARCHITECTURE.md section 7).

`tools`, `tool_choice` and `parallel_tool_calls` become one `ToolCalls`. Active strict functions keep their schemas
until the selected release checks support. False or null requests no enforcement.
"""
from __future__ import annotations

from ..core.primitives import ToolCalls
from .rejection import json_names, reject
from .tool_schema import check_parameters

TOOL_FIELD_NAMES = ("tools", "tool_choice", "parallel_tool_calls")
TOOL_TYPE = "function"                  # the only kind of tool definition accepted
NAMED_CHOICE_TYPE = "function"          # the `type` of a tool choice that names a function
CALL_TYPE = "function"                  # the `type` of a call in an assistant message
FUNCTION_KEYS = {"name", "description", "parameters", "strict"}
OPTIONAL_FUNCTION_TYPES = {"description": (str,), "parameters": (dict,), "strict": (bool, type(None))}
TOOL_CHOICES = ("auto", "none", "required")
CALL_KEYS = {"id", "type", "function"}
# SGLang v1.0.0 numbers each call it returns (`index`, S13); a client that sends the reply back as history keeps it.
CALL_REPLY_KEYS = {"index"}
CALL_FUNCTION_KEYS = {"name", "arguments"}


def tool_calls(body: dict) -> ToolCalls | None:
    """None when the body has none of the tool fields. `tool_choice` and `parallel_tool_calls` need `tools`."""
    given = [name for name in TOOL_FIELD_NAMES if name in body]
    if not given:
        return None
    if "tools" not in body:
        raise reject(given[0], "requires tools")
    tools = _tools(body["tools"])
    names = [tool["function"]["name"] for tool in tools]
    calls = ToolCalls(tools, _choice(body.get("tool_choice"), names), _parallel(body.get("parallel_tool_calls")))
    if calls.strict_names():
        _check_strict(tools, names)
    return calls


def _check_strict(tools: tuple[dict, ...], names: list[str]) -> None:
    if len(set(names)) != len(names):
        raise reject("tools", "strict calls require unique function names")
    functions = ((index, tool["function"]) for index, tool in enumerate(tools))
    for index, function in functions:
        _check_function(index, function)


def _check_function(index: int, function: dict) -> None:
    if function.get("strict"):
        check_parameters(f"tools[{index}].function.parameters", function.get("parameters"))


def _tools(value: object) -> tuple[dict, ...]:
    if not isinstance(value, list) or not value:
        raise reject("tools", "must be a non-empty list")
    return tuple(_tool(f"tools[{index}]", tool) for index, tool in enumerate(value))


def _tool(where: str, tool: object) -> dict:
    """The tool as the engine gets it: `strict`, when it is false or null, is left out."""
    if not isinstance(tool, dict) or set(tool) != {"type", "function"} or tool.get("type") != TOOL_TYPE:
        raise reject(where, 'must be {"type": "function", "function": {...}}')
    function = tool["function"]
    if not isinstance(function, dict) or set(function) - FUNCTION_KEYS or not _is_text(function.get("name")):
        raise reject(f"{where}.function", "must have a name, and only a description, parameters and strict besides")
    wrong = [key for key, kinds in OPTIONAL_FUNCTION_TYPES.items() if key in function
             and not isinstance(function[key], kinds)]
    if wrong:
        raise reject(f"{where}.function.{wrong[0]}", f"must be {json_names(OPTIONAL_FUNCTION_TYPES[wrong[0]])}")
    if function.get("strict"):
        return tool
    return {**tool, "function": {key: value for key, value in function.items() if key != "strict"}}


def _choice(value: object, names: list[str]) -> object:
    if value is None or value in TOOL_CHOICES:
        return value
    if not isinstance(value, dict) or set(value) != {"type", "function"} or value.get("type") != NAMED_CHOICE_TYPE:
        raise reject("tool_choice", 'must be "auto", "none", "required" or {"type": "function", "function": {"name"}}')
    function = value["function"]
    if not isinstance(function, dict) or set(function) != {"name"} or function["name"] not in names:
        raise reject("tool_choice", "must name one of the tools")
    return value


def _parallel(value: object) -> bool | None:
    if value is not None and not isinstance(value, bool):
        raise reject("parallel_tool_calls", "must be a boolean")
    return value


def history_calls(where: str, value: object) -> list:
    """The `tool_calls` of an assistant message in the history, as the engines take them."""
    if not isinstance(value, list) or not value:
        raise reject(f"{where}.tool_calls", "must be a non-empty list")
    return [_history_call(f"{where}.tool_calls[{index}]", call) for index, call in enumerate(value)]


def _history_call(where: str, call: object) -> dict:
    """A call as the engines take it; an `index` a reply carried is dropped."""
    keys = set(call) if isinstance(call, dict) else set()
    valid = CALL_KEYS <= keys <= CALL_KEYS | CALL_REPLY_KEYS and call.get("type") == CALL_TYPE
    function = call.get("function") if valid else None
    if not _is_call_function(function) or not _is_text(call.get("id")) or not _is_index(call.get("index", 0)):
        raise reject(where, 'must be {"id", "type": "function", "function": {"name", "arguments"}}, '
                            "with an integer index allowed")
    return {key: call[key] for key in CALL_KEYS}


def _is_call_function(function: object) -> bool:
    return (isinstance(function, dict) and set(function) == CALL_FUNCTION_KEYS and _is_text(function["name"])
            and isinstance(function["arguments"], str))


def _is_index(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value)
