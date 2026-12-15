"""What every adapter needs alike: limit checks, request lowerings and response fields shared across engines."""
from __future__ import annotations

from typing import Callable, Iterator, Mapping

from ..core.engine import Capability, ChatRequest, LaunchPatch, Lowering
from ..core.primitives import (Choices, Constraint, KVCachePrecision, LogProbs, Primitive, Reasoning, Sampling, Speculation,
                               ToolCalls, Weights)

RESPONSE_KEYS = ("id", "object", "created", "system_fingerprint", "choices", "usage")
IDENTIFY_TIMEOUT_SECONDS = 30
HEALTH_PATH = "/health"
# Where an engine reads the log-probabilities it returns, relative to a token mask: the `taken` limit of a declaration.
BEFORE_MASK = "before the token mask"


def check_limits(checks: Mapping[type, Callable], capability: Capability, primitive: Primitive) -> str | None:
    check = checks.get(type(primitive))
    if check is None:
        return None
    return check(capability.limits, primitive)


def kv_cache_problem(limits: Mapping[str, object], primitive: KVCachePrecision) -> str | None:
    if primitive.dtype not in limits["dtypes"]:
        return f"cache data type {primitive.dtype} is not declared"
    return None


def speculation_problem(limits: Mapping[str, object], primitive: Speculation) -> str | None:
    if primitive.method not in limits["methods"]:
        return f"speculative method {primitive.method} is not declared"
    maximum = limits.get("max_tokens")
    if maximum is not None and not 1 <= primitive.tokens <= maximum:
        return f"expected 1 to {maximum} draft tokens"
    return None


def formats_problem(limits: Mapping[str, object], primitive: Weights) -> str | None:
    if primitive.format in limits["formats"]:
        return None
    return f"checkpoint format {primitive.format} is not loaded"


def constraint_problem(limits: Mapping[str, object], primitive: Constraint) -> str | None:
    if primitive.kind not in limits["kinds"]:
        return f"constraint kind {primitive.kind} not carried"
    if primitive.kind == "grammar" and primitive.dialect not in limits["dialects"]:
        return f"grammar dialect {primitive.dialect} not accepted"
    return None


def fields_problem(limits: Mapping[str, object], primitive) -> str | None:
    """For a field set (`Sampling`, `Reasoning`): every field must be one the mechanism carries."""
    unknown = [name for name, _ in primitive.values if name not in limits["fields"]]
    if not unknown:
        return None
    return f"field(s) {unknown} not carried"


def _value_constraints(schema: Mapping) -> Iterator[str]:
    yield from {"pattern", "minimum", "maximum"}.intersection(schema)
    if "items" in schema:
        yield from _value_constraints(schema["items"])
    for nested in schema.get("properties", {}).values():
        yield from _value_constraints(nested)


def _strict_constraints(tools: ToolCalls) -> set[str]:
    functions = (tool["function"] for tool in tools.tools)
    return {key for function in functions if function.get("strict")
            for key in _value_constraints(function["parameters"])}


def tool_calls_problem(limits: Mapping[str, object], primitive: ToolCalls) -> str | None:
    """Limit keys: "tool_choice", the tool choice kinds the engine honours; "parallel_tool_calls", the values it
    honours; "strict_tool_choice", choices with native argument constraints;
    "strict_constraints", additional value constraints. With choice `none` the gateway sends no tool fields."""
    if not primitive.acts():
        return None
    kind = primitive.choice_kind()
    if kind not in limits["tool_choice"]:
        return f"tool_choice {kind} is not honoured (honoured: {', '.join(limits['tool_choice'])})"
    if primitive.strict_names() and kind not in limits.get("strict_tool_choice", ()):
        return f"strict tool arguments are not declared for tool_choice {kind}"
    missing = _strict_constraints(primitive).difference(limits.get("strict_constraints", ()))
    if missing:
        return f"strict parameter constraints not declared: {', '.join(sorted(missing))}"
    if primitive.parallel is not None and primitive.parallel not in limits["parallel_tool_calls"]:
        return f"parallel_tool_calls {str(primitive.parallel).lower()} is not honoured"
    return None


def tool_calls_lowering(capability: Capability, primitive: ToolCalls) -> Lowering:
    """The caller's tool fields as they came, on every engine; none of them when the tool choice is `none`."""
    given = {"tools": list(primitive.tools), "tool_choice": primitive.choice, "parallel_tool_calls": primitive.parallel}
    fields = {name: value for name, value in given.items() if value is not None} if primitive.acts() else {}
    return Lowering(capability, LaunchPatch(capability.settings), fields)


def logprobs_lowering(capability: Capability, primitive: LogProbs) -> Lowering:
    """The standard fields on every engine; `top_logprobs` only when the caller gave it."""
    top = {} if primitive.top is None else {"top_logprobs": primitive.top}
    return request_lowering(capability, {"logprobs": True, **top})


def choices_lowering(capability: Capability, primitive: Choices) -> Lowering:
    return request_lowering(capability, {"n": primitive.count})


def request_lowering(capability: Capability, fields: Mapping[str, object]) -> Lowering:
    return Lowering(capability, request=fields, guarantee=capability.guarantee)


def json_schema_field(json_schema: object) -> dict:
    """The caller's `json_schema` object as it came (ARCHITECTURE.md section 7)."""
    return {"response_format": {"type": "json_schema", "json_schema": json_schema}}


JSON_FORMAT_FIELDS = {
    "json_schema": json_schema_field,
    "json_object": lambda _: {"response_format": {"type": "json_object"}},
}


def chat_body(model: str, request: ChatRequest) -> dict:
    """The fields every engine's chat request starts from."""
    body: dict[str, object] = {"model": model, "messages": list(request.messages), "stream": request.stream}
    if request.stream and request.stream_options:
        body["stream_options"] = dict(request.stream_options)
    return body


def standard_answer(raw: Mapping[str, object]) -> dict:
    return {key: raw[key] for key in RESPONSE_KEYS if key in raw}


def reasoning_problem(limits, primitive: Reasoning) -> str | None:
    effort = dict(primitive.values).get("effort")
    if effort not in limits["efforts"]:
        return f"reasoning effort {effort!r} is not one of {limits['efforts']}"
    return fields_problem(limits, primitive)


def sampling_lowering(capability: Capability, primitive: Sampling) -> Lowering:
    return request_lowering(capability, dict(primitive.values))


def effort_lowering(capability: Capability, primitive: Reasoning) -> Lowering:
    return request_lowering(capability, {"reasoning_effort": dict(primitive.values)["effort"]})


def add_fields(engine: str, body: dict, fields: Mapping[str, object]) -> None:
    overlap = body.keys() & fields.keys()
    if overlap:
        raise ValueError(f"repeated {engine} request fields: {sorted(overlap)}")
    body.update(fields)
