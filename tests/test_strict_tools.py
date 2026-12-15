"""Native tool constraints at request resolution and after the engine's parser, including SSE."""
import io
import json

import pytest

from polyagent_inference.api import chat
from polyagent_inference.api.chat import ChatService
from polyagent_inference.api.normalize import FIELDS
from polyagent_inference.api.ops import OUTPUT_CHECKS
from polyagent_inference.api.server import Gateway
from polyagent_inference.core.plan import Catalogue
from polyagent_inference.core.planner import Planner
from polyagent_inference.core.technique import registry
from polyagent_inference.engines.vllm.adapter import VLLM
from thinker import THINKER, thinker_profile, thinker_store

CITY = {"type": "string", "enum": ["Seoul", "Busan"]}
PARAMETERS = {"type": "object", "properties": {"city": CITY}, "required": ["city"], "additionalProperties": False}
ARGUMENTS = '{"city":"Seoul"}'
NAMED = {"type": "function", "function": {"name": "weather"}}


def tool(schema=PARAMETERS, name="weather", strict=True):
    return {"type": "function", "function": {"name": name, "parameters": schema, "strict": strict}}


def call(arguments=ARGUMENTS, name="weather", identifier="c"):
    return {"id": identifier, "type": "function", "function": {"name": name, "arguments": arguments}}


def answer(*calls, finish="tool_calls"):
    message = {"role": "assistant", "content": None, "tool_calls": list(calls)}
    return {"choices": [{"index": 0, "finish_reason": finish, "message": message}]}


@pytest.fixture
def gateway(tmp_path):
    profile = thinker_profile({"use": "script_guard", "params": {"forbid": ["han"]}, "policy": "optional"})
    engine = VLLM(profile.release)
    plan = Planner(engine, thinker_store(tmp_path), Catalogue(registry(), FIELDS, tuple(OUTPUT_CHECKS))).plan(
        profile, THINKER)
    return Gateway({"thinker-chat": ChatService(plan, engine, "http://engine.invalid")})


@pytest.fixture
def sent(monkeypatch):
    bodies = []

    def send(method, url, request):
        bodies.append(request)
        if "tools" not in request:
            return 200, answer(finish="stop")
        return 200, answer(call())

    monkeypatch.setattr(chat, "request_json", send)
    return bodies


def post(gateway, **fields):
    body = {"model": "thinker-chat", "messages": [{"role": "user", "content": "weather"}],
            "tools": [tool()], **fields}
    return gateway.post(chat.COMPLETIONS_PATH, json.dumps(body).encode())


@pytest.mark.parametrize("choice", ["auto", "required", NAMED])
def test_strict_functions_are_carried_and_reported(gateway, sent, choice):
    reply = post(gateway, tool_choice=choice, parallel_tool_calls=False, tools=[tool(), tool(name="loose", strict=False)])
    assert (reply.status, sent[0]["tools"][0], "strict" in sent[0]["tools"][1]["function"],
            sent[0]["parallel_tool_calls"], reply.body["polyagent"]["caller"][0]["strict"]) == (
        200, tool(), False, False, ["weather"])


def test_inactive_tools_need_no_parameter_constraint(gateway, sent):
    reply = post(gateway, tools=[tool({})], tool_choice="none", parallel_tool_calls=False)
    assert (reply.status, set(sent[0]) & {"tools", "tool_choice", "parallel_tool_calls"},
            reply.body["polyagent"]["caller"][0]["sent"]) == (200, set(), False)


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("response", [answer(call(), finish="stop"), answer()])
def test_none_refuses_calls_and_call_finish(gateway, monkeypatch, strict, response):
    monkeypatch.setattr(chat, "request_json", lambda *args: (200, response))
    reply = post(gateway, tools=[tool(strict=strict)], tool_choice="none")
    assert (reply.status, reply.body["error"]["code"], "choices" in reply.body) == (502, "invalid_tool_call", False)


@pytest.mark.parametrize("change", [
    {"required": []}, {"required": ["city", "city"]}, {"required": [{}]}, {"additionalProperties": 0},
    {"properties": {"city": {**CITY, "pattern": "S.*"}}}, {"$ref": "#"}, {"anyOf": []},
    {"properties": {"city": {"type": "array"}}}, {"properties": {"city": {"type": "object"}}},
    {"properties": {"city": {"type": "string", "enum": []}}}, {"type": []},
])
def test_schema_outside_supported_subset_is_refused_before_send(gateway, sent, change):
    reply = post(gateway, tools=[tool({**PARAMETERS, **change})])
    assert (reply.status, reply.body["error"]["code"], sent) == (400, "unsupported_field", [])


def test_duplicate_tool_names_lose_ownership_of_a_schema(gateway, sent):
    reply = post(gateway, tools=[tool(), tool(strict=False)])
    assert (reply.status, sent) == (400, [])


def test_conflicting_mask_is_not_silently_disabled(gateway, sent):
    schema = {**PARAMETERS, "properties": {"city": {**CITY, "enum": ["東京"]}}}
    reply = post(gateway, tools=[tool(schema)])
    assert (reply.status, reply.body["error"]["code"], sent) == (400, "unrealizable", [])


def test_explicitly_disabled_guard_only_counts(gateway, sent, monkeypatch):
    schema = {**PARAMETERS, "properties": {"city": {**CITY, "enum": ["東京"]}}}
    monkeypatch.setattr(chat, "request_json", lambda *args: (200, answer(call('{"city":"東京"}'))))
    reply = post(gateway, tools=[tool(schema)], polyagent={"techniques": {"script_guard": False}})
    assert (reply.status, reply.body["polyagent"]["checks"][0]["count"]) == (200, 2)


@pytest.mark.parametrize("bad", [
    call("{}"), call('{"city":"Tokyo"}'), call('{"city":"Seoul","x":1}'), call('{"city":"Tokyo","city":"Seoul"}'),
    call('{"city":true}'), call(json.dumps(ARGUMENTS)), call("{"), call(name="other"), call(identifier=""),
    {"function": "bad"}, call(arguments=2),
])
def test_invalid_call_is_not_delivered(gateway, monkeypatch, bad):
    monkeypatch.setattr(chat, "request_json", lambda *args: (200, answer(bad)))
    reply = post(gateway)
    assert (reply.status, reply.body["error"]["code"], "choices" in reply.body) == (502, "invalid_tool_call", False)


@pytest.mark.parametrize("result, fields", [
    (answer(call(), finish="length"), {}), (answer(finish="stop"), {"tool_choice": "required"}),
    (answer(call(), call()), {}), (answer(call(), call(identifier="two")), {"parallel_tool_calls": False}),
    (answer(call(name="second")), {"tool_choice": NAMED, "tools": [tool(), tool(name="second")]}),
])
def test_choice_contract_is_checked(gateway, monkeypatch, result, fields):
    monkeypatch.setattr(chat, "request_json", lambda *args: (200, result))
    assert post(gateway, **fields).status == 502


@pytest.mark.parametrize("value, expected", [('{"i":1,"n":2.5,"b":true}', 200), ('{"i":true,"n":1,"b":true}', 502),
                                              ('{"i":1,"n":NaN,"b":true}', 502), ('{"i":1,"n":2,"b":1}', 502)])
def test_nested_array_elements_are_checked(gateway, monkeypatch, value, expected):
    types = {"i": "integer", "n": "number", "b": "boolean"}
    child = {**PARAMETERS, "properties": {k: {"type": v} for k, v in types.items()}, "required": list(types)}
    schema = {**PARAMETERS, "properties": {"city": {"type": "array", "items": child}}}
    monkeypatch.setattr(chat, "request_json", lambda *args: (200, answer(call('{"city":[' + value + ']}'))))
    assert post(gateway, tools=[tool(schema)]).status == expected


def event(delta, finish=None, index=0):
    choice = {"index": index, "delta": delta, "finish_reason": finish}
    return chat._event({"choices": [choice]})


FIRST = event({"tool_calls": [{"index": 0, **call('{"city":"')}]})
LAST = event({"tool_calls": [{"index": 0, "function": {"arguments": 'Seoul"}'}}]}, "tool_calls")
DONE = b"data: [DONE]\n\n"


def stream(gateway, monkeypatch, data, **fields):
    monkeypatch.setattr(chat, "open_stream", lambda *args: io.BytesIO(data))
    return b"".join(post(gateway, stream=True, **fields).body)


def test_valid_stream_retains_fragments_order_and_terminal_report(gateway, monkeypatch):
    data = stream(gateway, monkeypatch, FIRST + LAST + DONE)
    assert data.index(b"weather") < data.index(b"Seoul") < data.index(b"polyagent") < data.index(b"[DONE]")


@pytest.mark.parametrize("unexpected", [FIRST + LAST, event({}, "tool_calls")])
def test_none_never_relays_call_fragments_or_completion(gateway, monkeypatch, unexpected):
    data = stream(gateway, monkeypatch, unexpected + DONE, tool_choice="none")
    assert b"invalid_tool_call" in data and b"weather" not in data and DONE not in data


def test_none_still_streams_text(gateway, monkeypatch):
    data = stream(gateway, monkeypatch, event({"content": "hello"}, "stop") + DONE, tool_choice="none")
    assert b"hello" in data and b'"sent": false' in data and data.endswith(DONE)


@pytest.mark.parametrize("tail", [LAST, event({}, "length") + DONE, LAST.replace(b"Seoul", b"Tokyo") + DONE,
                                  chat._event({"error": {"code": "upstream"}}) + DONE, DONE])
def test_stream_errors_release_no_call_fragments(gateway, monkeypatch, tail):
    data = stream(gateway, monkeypatch, FIRST + tail)
    events = [line.removeprefix(b"data: ") for line in data.splitlines() if line]
    assert len(events) == 1 and "error" in json.loads(events[0])


def test_invalid_second_choice_blocks_both_calls(gateway, monkeypatch):
    second = event({"tool_calls": [{"index": 0, **call("{}")}]}, "tool_calls", 1)
    data = stream(gateway, monkeypatch, FIRST + second + LAST + DONE, n=2)
    assert (b"invalid_tool_call" in data, b"Seoul" in data) == (True, False)


def test_ordinary_text_cut_short_in_auto_keeps_its_length_finish(gateway, monkeypatch):
    response = event({"content": "hello"}, "length") + DONE
    data = stream(gateway, monkeypatch, response)
    assert b'"finish_reason": "length"' in data and data.endswith(DONE)


def test_early_text_does_not_wait_for_the_tool(gateway, monkeypatch):
    text = event({"content": "checking"})
    raw = io.BytesIO(text + FIRST + LAST + DONE)
    monkeypatch.setattr(chat, "open_stream", lambda *args: raw)
    reply = post(gateway, stream=True)
    try:
        assert b"checking" in next(iter(reply.body)) and raw.tell() < len(text + FIRST)
    finally:
        reply.body.close()


def test_interleaved_calls_are_checked_by_index(gateway, monkeypatch):
    second = event({"tool_calls": [{"index": 1, **call(identifier="another")}]})
    data = stream(gateway, monkeypatch, FIRST + second + LAST + DONE)
    assert b"another" in data and data.endswith(DONE)


def test_schema_of_one_tool_does_not_apply_to_another(gateway, monkeypatch):
    response = answer(call("{}", name="loose"))
    monkeypatch.setattr(chat, "request_json", lambda *args: (200, response))
    reply = post(gateway, tools=[tool(), tool(name="loose", strict=False)])
    assert reply.body["choices"] == response["choices"]


BOUNDED = {
    "type": "object",
    "properties": {"path": {"type": "string", "pattern": r"^/docs/[a-zA-Z0-9_-]{1,64}\.txt$"},
                   "version": {"type": "integer", "minimum": 1, "maximum": 2147483647}},
    "required": ["path", "version"], "additionalProperties": False,
}


@pytest.mark.parametrize("path, version, expected", [
    ("/docs/x.txt", 1, 200), ("/docs/" + "Z" * 64 + ".txt", 2147483647, 200),
    ("/docs/x.txt", 0, 502), ("/docs/x.txt", True, 502), ("/docs/x.txt", 2147483648, 502),
    ("/docs/x.txt\n", 1, 502), ("/docs/" + "a" * 65 + ".txt", 1, 502), ("/docs/../x.txt", 1, 502),
])
def test_constraints_are_preserved_and_applied_after_decoding(gateway, monkeypatch, path, version, expected):
    def generate(method, url, body):
        assert body["tools"] == [tool(BOUNDED)]
        assert body["parallel_tool_calls"] is False
        return 200, answer(call(json.dumps({"path": path, "version": version})))

    monkeypatch.setattr(chat, "request_json", generate)
    reply = post(gateway, tools=[tool(BOUNDED)], parallel_tool_calls=False)
    assert reply.status == expected


def test_escaped_invalid_path_is_held_until_the_final_stream_check(gateway, monkeypatch):
    first = event({"tool_calls": [{"index": 0, **call(r'{"path":"/docs/a\u00')}]})
    rest = event({"tool_calls": [{"index": 0, "function": {"arguments": '2fb.txt","version":1}'}}]}, "tool_calls")
    data = stream(gateway, monkeypatch, first + rest + DONE, tools=[tool(BOUNDED)])
    assert b"invalid_tool_call" in data and b"weather" not in data and DONE not in data


@pytest.mark.parametrize("field", [
    {"type": "string", "pattern": "^(a+)+$"},
    {"type": "string", "pattern": "^[a-z]{5,2}$"},
    {"type": "integer", "minimum": True},
    {"type": "integer", "minimum": 3, "maximum": 2},
])
def test_unusable_constraints_are_rejected_before_generation(gateway, sent, field):
    schema = {**PARAMETERS, "properties": {"city": field}}
    reply = post(gateway, tools=[tool(schema)])
    assert (reply.status, sent) == (400, [])
