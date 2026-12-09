"""What every adapter needs alike: limit checks, request lowerings and response fields shared across engines."""
from __future__ import annotations

from typing import Mapping

from ..core.engine import Capability, ChatRequest, Lowering
from ..core.primitives import Constraint, Weights

RESPONSE_KEYS = ("id", "object", "created", "choices", "usage")
IDENTIFY_TIMEOUT_SECONDS = 30
HEALTH_PATH = "/health"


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


def request_lowering(capability: Capability, fields: Mapping[str, object]) -> Lowering:
    return Lowering(capability, request=fields, guarantee=capability.guarantee)


def json_schema_field(schema: object) -> dict:
    return {"response_format": {"type": "json_schema",
                                "json_schema": {"name": "response", "strict": True, "schema": schema}}}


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
