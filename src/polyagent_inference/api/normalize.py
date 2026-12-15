"""Validate a Chat Completions body against a closed schema and turn its fields into primitives
(ARCHITECTURE.md section 7)."""
from __future__ import annotations

from dataclasses import dataclass

from ..core.engine import ChatRequest
from ..core.plan import FieldSpec
from ..core.primitives import Choices, Constraint, LogProbs, Phase, Reasoning, Sampling, TokenBias, ToolCalls
from ..core.request import CallerField
from ..core.technique import Guarantee
from .images import checked_image_part, is_image
from .rejection import json_names, reject
from .tools import TOOL_FIELD_NAMES, history_calls, tool_calls

LOGPROBS_FIELD_NAMES = ("logprobs", "top_logprobs")
TOP_LOGPROBS_RANGE = (0, 20)          # the standard's bound, the same on every engine
SAMPLING_FIELD_NAMES = ("temperature", "top_p", "presence_penalty", "frequency_penalty", "seed", "stop",
                        "max_tokens", "max_completion_tokens")
# The constraint kinds `response_format` accepts; `text` asks for none.
RESPONSE_FORMAT_KINDS = frozenset({"json_object", "json_schema"})
# Standard field -> what it becomes. The planner uses this to decide which fields a plan accepts.
FIELDS: dict[str, FieldSpec] = {
    **{name: FieldSpec(Sampling) for name in SAMPLING_FIELD_NAMES},
    "logit_bias": FieldSpec(TokenBias),
    "response_format": FieldSpec(Constraint, Guarantee.HARD, Phase.ANSWER, RESPONSE_FORMAT_KINDS),
    "reasoning_effort": FieldSpec(Reasoning),
    **{name: FieldSpec(ToolCalls) for name in TOOL_FIELD_NAMES},
    **{name: FieldSpec(LogProbs) for name in LOGPROBS_FIELD_NAMES},
    "n": FieldSpec(Choices),
}
GATEWAY_FIELDS = {"model", "messages", "stream", "stream_options", "polyagent"}
IGNORED_FIELDS = {"user", "metadata", "store"}     # accepted, not forwarded; they do not change the output
MESSAGE_KEYS = {"role", "content", "name"}
ASSISTANT_KEYS = MESSAGE_KEYS | {"tool_calls"}
TOOL_MESSAGE_KEYS = {"role", "content", "tool_call_id"}
NULL = (type(None),)
# Keys of the engines' own replies that a client echoes back when it appends a reply to the history, with the values
# those replies held (the round-8 captures): vLLM `refusal`, `audio` and `function_call` (null) and the reasoning as
# `reasoning_content` through the gateway or `reasoning` from the engine itself; SGLang `reasoning_content`.
# They are accepted with these values and not sent on: reasoning text of an earlier turn is dropped.
REPLY_ONLY_KEYS = {"refusal": NULL, "audio": NULL, "function_call": NULL,
                   "reasoning_content": (str, type(None)), "reasoning": (str, type(None))}
TEXT_PART_SEPARATOR = "\n"
NUMBER_RANGES = {"temperature": (0, 2), "top_p": (0, 1), "presence_penalty": (-2, 2), "frequency_penalty": (-2, 2)}
BIAS_RANGE = (-100, 100)
JSON_SCHEMA_KEYS = {"name", "schema", "strict", "description"}


@dataclass(frozen=True)
class Normalized:
    request: ChatRequest
    caller: list[CallerField]
    switched_off: list[str]


def normalize(body: object) -> Normalized:
    if not isinstance(body, dict):
        raise reject("body", "must be a JSON object")
    _check_field_names(body)
    _check_store(body)
    request = ChatRequest(model=_model(body), messages=_messages(body), stream=_stream(body),
                          stream_options=_stream_options(body))
    caller = [*_sampling(body), *_token_bias(body), *_response_format(body), *_reasoning(body), *_tools(body),
              *_logprobs(body), *_choices(body)]
    return Normalized(request, caller, _switched_off(body))


def _check_field_names(body: dict) -> None:
    unknown = sorted(set(body) - set(FIELDS) - GATEWAY_FIELDS - IGNORED_FIELDS)
    if unknown:
        raise reject(unknown[0], "unknown field")


def _check_store(body: dict) -> None:
    """Accept false or null because the gateway does not store completions."""
    store = body.get("store")
    if store is None or store is False:
        return
    raise reject("store", "must be false or null: nothing is stored")


def _model(body: dict) -> str:
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise reject("model", "is required")
    return model


def _messages(body: dict) -> tuple:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise reject("messages", "must be a non-empty list")
    return tuple(_message(index, message) for index, message in enumerate(messages))


def _message(index: int, message: object) -> dict:
    """A message with a role of system, developer, user, assistant or tool and its content as one string."""
    where = f"messages[{index}]"
    role = message.get("role") if isinstance(message, dict) else None
    read = MESSAGE_READERS.get(role) if isinstance(role, str) else None
    if read is None:
        raise reject(where, "must have a role of system, developer, user, assistant or tool")
    return read(where, message)


def _text_message(where: str, message: dict) -> dict:
    _require_message_keys(where, message, MESSAGE_KEYS)
    return {**message, "content": _content(where, message.get("content"))}


def _user_message(where: str, message: dict) -> dict:
    """A message with an image keeps its parts as they came; any other has its text parts joined."""
    content = message.get("content")
    if not isinstance(content, list) or not any(is_image(part) for part in content):
        return _text_message(where, message)
    _require_message_keys(where, message, MESSAGE_KEYS)
    return {**message, "content": [_kept_part(f"{where}.content[{index}]", part) for index, part in enumerate(content)]}


def _kept_part(where: str, part: object) -> dict:
    if is_image(part):
        return checked_image_part(where, part)
    _text_part(where, part)
    return part


def _assistant_message(where: str, message: dict) -> dict:
    """An assistant turn, without the keys only a reply carries; when it called tools its content may be null."""
    message = _without_reply_keys(where, message)
    if "tool_calls" not in message:
        return _text_message(where, message)
    _require_message_keys(where, message, ASSISTANT_KEYS)
    content = message.get("content")
    text = None if content is None else _content(where, content)
    return {**message, "content": text, "tool_calls": history_calls(where, message["tool_calls"])}


def _without_reply_keys(where: str, message: dict) -> dict:
    wrong = [key for key, kinds in REPLY_ONLY_KEYS.items() if key in message and not isinstance(message[key], kinds)]
    if wrong:
        raise reject(f"{where}.{wrong[0]}", f"must be {json_names(REPLY_ONLY_KEYS[wrong[0]])}")
    return {key: value for key, value in message.items() if key not in REPLY_ONLY_KEYS}


def _tool_message(where: str, message: dict) -> dict:
    """A tool result: the id of the call it answers and its content."""
    _require_message_keys(where, message, TOOL_MESSAGE_KEYS)
    call_id = message.get("tool_call_id")
    if not isinstance(call_id, str) or not call_id:
        raise reject(f"{where}.tool_call_id", "must be a non-empty string")
    return {**message, "content": _content(where, message.get("content"))}


def _require_message_keys(where: str, message: dict, keys: set[str]) -> None:
    if set(message) - keys:
        raise reject(where, f"may have only the keys {sorted(keys)} for its role")


MESSAGE_READERS = {"system": _text_message, "developer": _text_message, "user": _user_message,
                   "assistant": _assistant_message, "tool": _tool_message}


def _content(where: str, content: object) -> str:
    """A string, or a list of text parts, which are joined with newlines."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list) or not content:
        raise reject(f"{where}.content", "must be a string or a non-empty list of text parts")
    return TEXT_PART_SEPARATOR.join(_text_part(f"{where}.content[{index}]", part) for index, part in enumerate(content))


def _text_part(where: str, part: object) -> str:
    kind = part.get("type") if isinstance(part, dict) else None
    if kind != "text" or not isinstance(part.get("text"), str) or set(part) - {"type", "text"}:
        raise reject(where, f"only text parts ({{\"type\": \"text\", \"text\": ...}}) and, in a user message, "
                            f"image_url parts are supported, got {kind!r}")
    return part["text"]


def _stream(body: dict) -> bool:
    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise reject("stream", "must be a boolean")
    return stream


def _stream_options(body: dict) -> dict | None:
    options = body.get("stream_options")
    if options is None:
        return None
    if not isinstance(options, dict) or set(options) - {"include_usage"}:
        raise reject("stream_options", "only include_usage is supported")
    if not isinstance(options.get("include_usage", False), bool):
        raise reject("stream_options.include_usage", "must be a boolean")
    if options.get("include_usage") and not body.get("stream"):
        raise reject("stream_options.include_usage", "requires stream: true")
    return options


# Sampling fields. Each reader returns the value for the service's own field name.

def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _ranged_number(name: str, value: object) -> object:
    low, high = NUMBER_RANGES[name]
    if not _is_number(value) or not low <= value <= high:
        raise reject(name, f"must be a number from {low} to {high}")
    return value


def _seed(name: str, value: object) -> object:
    if not _is_integer(value):
        raise reject(name, "must be an integer")
    return value


def _stop(name: str, value: object) -> object:
    stops = [value] if isinstance(value, str) else value
    if not isinstance(stops, list) or not stops or not all(isinstance(stop, str) and stop for stop in stops):
        raise reject(name, "must be a string or a list of strings")
    return tuple(stops)


def _token_limit(name: str, value: object) -> object:
    if not _is_integer(value) or value < 1:
        raise reject(name, "must be a positive integer")
    return value


SAMPLING_READERS = {
    **{name: (name, _ranged_number) for name in NUMBER_RANGES},
    "seed": ("seed", _seed),
    "stop": ("stop", _stop),
    "max_tokens": ("max_tokens", _token_limit),
    "max_completion_tokens": ("max_tokens", _token_limit),
}


LIMIT_FIELDS = ("max_tokens", "max_completion_tokens")


def _sampling(body: dict) -> list[CallerField]:
    """Both length fields become one `max_tokens`; when both are given they must agree."""
    fields = [_sampling_field(name, body[name]) for name in SAMPLING_READERS if name in body]
    limits = [caller_field for caller_field in fields if caller_field.name in LIMIT_FIELDS]
    if len({caller_field.primitive for caller_field in limits}) > 1:
        raise reject("max_completion_tokens", "differs from max_tokens")
    return [caller_field for caller_field in fields if caller_field not in limits[1:]]


def _sampling_field(name: str, value: object) -> CallerField:
    target, read = SAMPLING_READERS[name]
    return CallerField(name, Sampling(((target, read(name, value)),)))


def _token_bias(body: dict) -> list[CallerField]:
    raw = body.get("logit_bias")
    if raw is None:
        return []
    low, high = BIAS_RANGE
    if not isinstance(raw, dict) or not all(_is_number(value) and low <= value <= high for value in raw.values()):
        raise reject("logit_bias", f"must map token ids to numbers from {low} to {high}")
    entries = {_token_id(token): float(value) for token, value in raw.items()}
    if len(entries) != len(raw):
        raise reject("logit_bias", "multiple keys identify the same token")
    bias = TokenBias(tuple(sorted(entries.items())))
    return [CallerField("logit_bias", bias)] if bias.bias else []


def _token_id(token: str) -> int:
    if not token.isascii() or not token.isdecimal():
        raise reject("logit_bias", "keys must be non-negative decimal token ids")
    try:
        return int(token)
    except ValueError:
        raise reject("logit_bias", "keys must be token ids") from None


def _response_format(body: dict) -> list[CallerField]:
    if "response_format" not in body:
        return []
    constraint = _constraint(body["response_format"])
    return [CallerField("response_format", constraint, Guarantee.HARD)] if constraint else []


def _constraint(value: object) -> Constraint | None:
    kind = value.get("type") if isinstance(value, dict) else None
    reader = CONSTRAINT_READERS.get(kind) if isinstance(kind, str) else None
    if reader is None:
        raise reject("response_format", "must be text, json_object, or json_schema with a schema")
    return reader(value)


def _text_format(value: dict) -> None:
    _require_keys(value, {"type"})
    return None


def _json_object_format(value: dict) -> Constraint:
    _require_keys(value, {"type"})
    return Constraint("json_object", None, Phase.ANSWER)


def _json_schema_format(value: dict) -> Constraint:
    """The caller's `json_schema` object goes to the engine as given: `name`, which the standard requires (the vLLM
    build refused a schema without it, D50), `schema`, and `description` and `strict` when given."""
    _require_keys(value, {"type", "json_schema"})
    inner = value["json_schema"]
    if not isinstance(inner, dict) or set(inner) - JSON_SCHEMA_KEYS or not isinstance(inner.get("schema"), dict):
        raise reject("response_format", "json_schema must hold a schema object")
    if not isinstance(inner.get("name"), str) or not inner["name"]:
        raise reject("response_format.json_schema.name", "is required, a non-empty string")
    if inner.get("strict") is not None and not isinstance(inner["strict"], bool):
        raise reject("response_format.json_schema.strict", "must be a boolean or null")
    return Constraint("json_schema", dict(inner), Phase.ANSWER)


def _require_keys(value: dict, keys: set[str]) -> None:
    if set(value) != keys:
        raise reject("response_format", f"must have exactly the keys {sorted(keys)}")


CONSTRAINT_READERS = {"text": _text_format, "json_object": _json_object_format, "json_schema": _json_schema_format}


def _reasoning(body: dict) -> list[CallerField]:
    """The value is checked against what the engine declares when the field resolves."""
    if "reasoning_effort" not in body:
        return []
    effort = body["reasoning_effort"]
    if not isinstance(effort, str) or not effort:
        raise reject("reasoning_effort", "must be a string")
    return [CallerField("reasoning_effort", Reasoning((("effort", effort),)))]


def _tools(body: dict) -> list[CallerField]:
    """The three tool fields become one primitive, reported under `tools`."""
    primitive = tool_calls(body)
    return [CallerField("tools", primitive)] if primitive else []


def _logprobs(body: dict) -> list[CallerField]:
    """`logprobs: true`, with `top_logprobs` from 0 to 20 when given, becomes one primitive, reported under
    `logprobs`. `false` or null asks for nothing."""
    wanted = body.get("logprobs")
    if wanted is not None and not isinstance(wanted, bool):
        raise reject("logprobs", "must be a boolean")
    top = body.get("top_logprobs")
    if top is not None and not wanted:
        raise reject("top_logprobs", "requires logprobs: true")
    low, high = TOP_LOGPROBS_RANGE
    if top is not None and not (_is_integer(top) and low <= top <= high):
        raise reject("top_logprobs", f"must be an integer from {low} to {high}")
    return [CallerField("logprobs", LogProbs(top))] if wanted else []


def _choices(body: dict) -> list[CallerField]:
    """`n` above 1 asks for that many answers; 1 asks for nothing."""
    count = body.get("n", 1)
    if not _is_integer(count) or count < 1:
        raise reject("n", "must be a positive integer")
    return [CallerField("n", Choices(count))] if count > 1 else []


def _switched_off(body: dict) -> list[str]:
    extension = body.get("polyagent", {})
    switches = extension.get("techniques", {}) if isinstance(extension, dict) else None
    if not isinstance(switches, dict) or set(extension) - {"techniques"}:
        raise reject("polyagent", 'only {"techniques": {name: false}} is accepted')
    kept_on = [name for name, value in switches.items() if value is not False]
    if kept_on:
        raise reject(f"polyagent.techniques.{kept_on[0]}", "only false is accepted")
    return list(switches)
