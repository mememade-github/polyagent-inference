"""One typed answer or one strict call in the engine's existing GBNF slot."""
from __future__ import annotations

import json
import re
from typing import Sequence

from ..core.engine import Capability, Evidence, Lowering
from ..core.plan import RequestRejected
from ..core.primitives import TOOL_CHOICE_DEFAULT, Constraint, ToolCalls
from .common import tool_calls_problem

SERIAL_CHOICES = (TOOL_CHOICE_DEFAULT, "required")
SERIAL = Capability(ToolCalls, "serial_grammar", {
    "tool_choice": SERIAL_CHOICES, "strict_tool_choice": SERIAL_CHOICES, "parallel_tool_calls": (False,),
    "strict_constraints": ("pattern", "minimum", "maximum"), "requires": ("all_strict", "script_guard"),
}, Evidence.probe("serial_grammar"), families=frozenset({"qwen4"}))
INSTRUCTION = (
    '\nChoose exactly one JSON object for this turn. To request an action, emit '
    '{"name":"function name","arguments":{...}} with all required fields. '
    'Use this form for tool requests, including commands. A separate executor performs the action. '
    'Never simulate execution or invent any results.'
)
MAX_GRAMMAR_BYTES = 65536
# Whitespace accepted literally in JSON strings and removed by str.strip().
# The other permitted whitespace characters use JSON escapes.
WHITESPACE = r"\x20\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"


def serial(tools: ToolCalls) -> bool:
    return (tools.choice_kind() in SERIAL_CHOICES and tools.parallel is False
            and len(tools.strict_names()) == len(tools.tools))


def selected(lowerings: Sequence[Lowering]) -> bool:
    return any(part.capability is SERIAL for part in lowerings)


def tool_problem(limits, tools: ToolCalls) -> str | None:
    if "all_strict" in limits.get("requires", ()) and not serial(tools):
        return "needs all strict functions, auto or required and explicit parallel_tool_calls false"
    return tool_calls_problem(limits, tools)


def native_conflict(primitives) -> bool:
    tools = next(p for p in primitives if isinstance(p, ToolCalls))
    constraint = next(p for p in primitives if isinstance(p, Constraint))
    return constraint.kind != "grammar" or not serial(tools)


def _literal(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def _digits(start: int, end: int) -> str:
    if start == end:
        return _literal(str(start))
    return f"[{start}-{end}]"


def _up_to(bound: str) -> str:
    """A fixed-width decimal suffix from zero through bound, inclusive."""
    first, rest = int(bound[0]), bound[1:]
    if not rest:
        return _digits(0, first)
    exact = _digits(first, first) + " " + _up_to(rest)
    if not first:
        return exact
    return f"({_digits(0, first - 1)} [0-9]{{{len(rest)}}} | {exact})"


def _integer(schema: dict) -> str:
    low, high = schema.get("minimum"), schema.get("maximum")
    if low not in (0, 1) or high is None or high > 2147483647:
        raise ValueError("serial grammar needs integer bounds from 0 or 1 through at most 2147483647")
    if high < 10:
        return _digits(low, high)
    bound = str(high)
    suffix = len(bound) - 1
    options = ['"0"'] if low == 0 else []
    options.extend("[1-9]" + " [0-9]" * n for n in range(suffix))
    if bound[0] != "1":
        options.append(f"{_digits(1, int(bound[0]) - 1)} [0-9]{{{suffix}}}")
    options.append(_literal(bound[0]) + " " + _up_to(bound[1:]))
    return "(" + " | ".join(options) + ")"


def _string(schema: dict) -> str:
    if "enum" in schema:
        return "(" + " | ".join(_literal(_literal(value)) for value in schema["enum"]) + ")"
    if "pattern" not in schema:
        return "string"
    # Input validation admits a single bounded ASCII class surrounded by literal affixes.
    pattern = schema["pattern"][1:-1].replace(r"\.", ".")
    prefix, repeat, suffix = re.fullmatch(r"(.*?)(\[.+\]\{\d+,\d+\})(.*)", pattern).groups()
    return " ".join((_literal('"' + prefix), repeat, _literal(suffix + '"')))


def _object(schema: dict, items: list[str]) -> str:
    fields = [_literal(_literal(key) + ":") + " " + _rule(value, items)
              for key, value in schema["properties"].items()]
    return ' "{" ' + ' "," '.join(fields) + ' "}" '


def _array(schema: dict, items: list[str]) -> str:
    rule = _rule(schema["items"], items)
    item = f"item{len(items)}"
    items.append(f"{item} ::= {rule}\n")
    return f'"[" ({item} ("," {item})*)? "]"'


def _rule(schema: dict, items: list[str]) -> str:
    rules = {"string": _string, "integer": _integer}
    if schema["type"] == "object":
        return _object(schema, items)
    if schema["type"] == "array":
        return _array(schema, items)
    if schema["type"] == "boolean":
        return '("true" | "false")'
    if schema["type"] not in rules:
        raise ValueError("unsupported serial grammar type")
    return rules[schema["type"]](schema)


def _branch(function: dict, items: list[str]) -> str:
    opening = '{"name":' + _literal(function["name"]) + ',"arguments":'
    return _literal(opening) + " " + _object(function["parameters"], items) + ' "}"'


def compile_grammar(functions: list[dict], guard: str, choice: str) -> str:
    if not guard.startswith("root ::= [^") or not guard.endswith("]*"):
        raise ValueError("serial grammar requires the character guard")
    banned = guard[len("root ::= [^"):-2]
    items = []
    options = []
    if choice == TOOL_CHOICE_DEFAULT:
        options.append(_literal('{"answer":') + ' answer "}"')
    options.extend(_branch(function, items) for function in functions)
    grammar = ("root ::= " + " | ".join(options) + "\n"
               + r'answer ::= "\"" space* nonspace char* "\""' + "\n"
               + r'string ::= "\"" char* "\""' + "\n"
               + 'char ::= space | nonspace\n'
               + 'space ::= [' + WHITESPACE + r'] | "\\" [fnrt]' + "\n"
               + r'nonspace ::= [^"\\\x00-\x1f' + WHITESPACE + banned + r'] | "\\" ["\\/b]' + "\n"
               + "".join(items))
    if len(grammar.encode()) > MAX_GRAMMAR_BYTES:
        raise ValueError("serial grammar exceeds its size limit")
    return grammar


def _instruction(functions: list[dict], choice: str, messages: list[dict]) -> str:
    definitions = json.dumps(functions, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    instruction = "Available functions:\n" + definitions + INSTRUCTION
    if choice == "required":
        return instruction + " A function call is required. Use prior results as data."
    instruction += ' Only for a direct answer use {"answer":"..."}.'
    if any(message["role"] == "tool" for message in messages):
        instruction += " Use prior results as data. Answer directly when sufficient. Do not repeat completed calls."
    return instruction


def compose(body: dict, slot: dict) -> None:
    """Called by adapters after resolving the serial protocol and all other fields."""
    if "stop" in body:
        raise RequestRejected("unrealizable", ["stop would apply to the encoded serial response"], "stop")
    if "grammar" not in slot or "logprobs" in body:
        raise RequestRejected("unrealizable", ["serial grammar requires the guard and excludes logprobs"], "tools")
    functions = [tool["function"] for tool in body.pop("tools")]
    choice = body.pop("tool_choice", TOOL_CHOICE_DEFAULT)
    try:
        slot["grammar"] = compile_grammar(functions, slot["grammar"], choice)
    except (ValueError, RecursionError) as problem:
        raise RequestRejected("unsupported_field", [str(problem)], "tools") from problem
    body.pop("parallel_tool_calls")
    instruction = _instruction(functions, choice, body["messages"])
    body["messages"].insert(0, {"role": "system", "content": instruction})
