"""Guarded single-call requests through both grammar adapters and the caller-facing stream."""
import io
import json

import pytest

from polyagent_inference import cli
from polyagent_inference.api import chat
from polyagent_inference.api.chat import ChatService

FIELDS = {"path": {"type": "string", "pattern": r"^/memories/[a-zA-Z0-9_-]{1,64}\.txt$"},
          "version": {"type": "integer", "minimum": 1, "maximum": 2147483647}}
PARAMETERS = {"type": "object", "additionalProperties": False, "properties": FIELDS, "required": list(FIELDS)}
FUNCTION = {"name": "read_document", "strict": True, "parameters": PARAMETERS}
TOOL = {"type": "function", "function": FUNCTION}
MESSAGES = [{"role": "system", "content": "Respond concisely."}, {"role": "user", "content": "Read the document."}]
REQUEST = {"messages": MESSAGES, "tools": [TOOL], "tool_choice": "auto", "parallel_tool_calls": False}
ARGS = {"path": "/memories/demo.txt", "version": 3}
CALL = json.dumps({"name": "read_document", "arguments": ARGS})
DONE = b"data: [DONE]\n\n"


@pytest.fixture(params=["basalt", "magnitude"])
def service(request, tmp_path, monkeypatch):
    profile = f"qwen4-rtx5090-{request.param}-chat"
    setup = cli.load_setup(cli.parser().parse_args(["--home", str(tmp_path), "plan", profile]))
    monkeypatch.setenv("MAGNITUDE_ICN_AUTH_TOKEN", "test")
    return ChatService(setup.plan(), setup.engine, "http://engine.invalid")


def body(service, **fields):
    return {"model": service.name(), **REQUEST, **fields}


def answer(content, finish="stop", **fields):
    message = {"role": "assistant", "content": content, **fields}
    return {"choices": [{"index": 0, "message": message, "finish_reason": finish}]}


def complete(service, monkeypatch, response, **fields):
    monkeypatch.setattr(chat, "request_json", lambda *args: (200, response))
    return service.complete(body(service, **fields))


def test_preview_and_generation_leave_the_profile_and_messages_untouched(service, monkeypatch):
    sent = []
    ordinary = body(service, tool_choice="none")
    before = json.dumps(service._prepare(ordinary).engine_body)
    preview = service.preview(body(service))
    def send(method, url, request):
        sent.append(request)
        return 200, answer(CALL)

    monkeypatch.setattr(chat, "request_json", send)
    reply = service.complete(body(service))
    after = json.dumps(service._prepare(ordinary).engine_body)
    via = next(field["via"] for field in preview.body["caller"] if field["field"] == "tools")
    assert (via, reply.status, sent[0]["messages"][1:], "tools" in sent[0], after) == (
        "serial_grammar", 200, MESSAGES, False, before)


@pytest.mark.parametrize("tool_choice", ["auto", "required"])
def test_complete_validated_call(service, monkeypatch, tool_choice):
    reply = complete(service, monkeypatch, answer(CALL), tool_choice=tool_choice)
    response_choice, = reply.body["choices"]
    call, = response_choice["message"]["tool_calls"]
    function = call["function"]
    assert (response_choice["finish_reason"], bool(call["id"]), function["name"], json.loads(function["arguments"])) == (
        "tool_calls", True, "read_document", ARGS)


def test_json_in_an_answer_and_reasoning_stays_text(service, monkeypatch):
    response = answer(json.dumps({"answer": CALL}), reasoning_content=CALL)
    choice, = complete(service, monkeypatch, response).body["choices"]
    assert choice["message"] == {"role": "assistant", "content": CALL, "reasoning_content": CALL}


@pytest.mark.parametrize("response", [
    answer(CALL, "length"), answer(CALL, tool_calls=[{}]), answer(CALL.replace("3}", "0}")),
    answer(CALL.replace("demo", "..")), answer(CALL.replace("read_document", "other")),
    answer('{"answer":"first","answer":"second"}'), answer('{"answer":"\\u4e2d"}'),
    answer('{"answer":"","name":"read_document","arguments":{}}'), answer("not json"), answer("[]"),
    answer(""), answer(None), answer('{"answer":"\\ud800"}'), answer('{"answer":NaN}'),
])
def test_no_incomplete_ambiguous_or_unchecked_call(service, monkeypatch, response):
    reply = complete(service, monkeypatch, response)
    assert (reply.status, reply.body["error"]["code"], "choices" in reply.body) == (502, "invalid_tool_call", False)


@pytest.mark.parametrize("fields", [
    {"polyagent": {"techniques": {"script_guard": False}}},
    {"parallel_tool_calls": True}, {"tool_choice": {"type": "function", "function": {"name": "read_document"}}},
    {"tool_choice": "required", "parallel_tool_calls": True},
    {"tools": [{**TOOL, "function": {**FUNCTION, "name": "東京"}}]},
    {"tools": [TOOL, {"type": "function", "function": {"name": "other"}}]},
    {"response_format": {"type": "json_object"}},
])
def test_never_weaken_a_request_to_fit_the_serial_protocol(service, fields):
    assert service.preview(body(service, **fields)).status == 400


def event(**data):
    return f"data: {json.dumps(data)}\n\n".encode()


def fragment(content, finish=None, **fields):
    choice = {"index": 0, "delta": {"content": content, **fields}, "finish_reason": finish}
    return event(choices=[choice], id="test")


def stream(service, monkeypatch, data, **fields):
    monkeypatch.setattr(chat, "open_stream", lambda *args: io.BytesIO(data))
    result = service.stream(body(service, stream=True, stream_options={"include_usage": True}, **fields))
    return list(result.body)


def test_required_rejects_a_direct_answer_in_both_modes(service, monkeypatch):
    text = '{"answer":"done"}'
    reply = complete(service, monkeypatch, answer(text), tool_choice="required")
    only, = stream(service, monkeypatch, fragment(text, "stop") + DONE, tool_choice="required")
    event = json.loads(only[6:])
    assert (reply.status, set(reply.body), set(event), event["error"]["code"]) == (
        502, {"error"}, {"error"}, "invalid_tool_call")


@pytest.mark.parametrize("tool_choice", ["auto", "required"])
def test_stream_holds_fragments_and_preserves_usage(service, monkeypatch, tool_choice):
    usage = {"total_tokens": 87}
    wire = fragment(CALL[:10]) + fragment(CALL[10:], "stop") + event(choices=[], usage=usage) + DONE
    chunks = stream(service, monkeypatch, wire, tool_choice=tool_choice)
    parsed = [json.loads(chunk[6:]) for chunk in chunks[:-1]]
    data, finish, metering, report = parsed
    response_choice, = data["choices"]
    call, = response_choice["delta"]["tool_calls"]
    terminal = [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]
    assert (response_choice["finish_reason"], call["index"], json.loads(call["function"]["arguments"]),
            finish["choices"], metering["choices"], report["polyagent"]["profile"],
            [item.get("usage") for item in parsed], chunks[-1]) == (
        None, 0, ARGS, terminal, [], service.name(), [None, None, usage, None], DONE)


BLANK = ["", " ", "\r\n\t", "\u0085\u00a0\u2004\u3000"]


@pytest.mark.parametrize("value, expected", [
    *[({"answer": text}, False) for text in BLANK],
    *[({"answer": text + "서울" + text}, True) for text in BLANK],
    *[({"name": "search", "arguments": {"query": text}}, True) for text in BLANK],
    ({"answer": "東京"}, False),
])
@pytest.mark.parametrize("choice", ["auto", "required"])
def test_serial_grammar_distinguishes_an_answer_from_an_argument(service, value, expected, choice):
    gbnf = pytest.importorskip("gbnf")
    parameters = {**PARAMETERS, "properties": {"query": {"type": "string"}}, "required": ["query"]}
    tool = {**TOOL, "function": {**FUNCTION, "name": "search", "parameters": parameters}}
    request = service._prepare(body(service, tools=[tool], tool_choice=choice)).engine_body
    grammar = gbnf.GBNF(request.get("response_format", request)["grammar"])

    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    try:
        accepted = any(isinstance(rule, gbnf.RuleEnd) for rule in grammar.add(encoded))
    except gbnf.InputParseError:
        accepted = False
    assert accepted is (expected and (choice == "auto" or "name" in value))


@pytest.mark.parametrize("value", BLANK)
def test_blank_answer_cannot_release_a_choice(service, monkeypatch, value):
    encoded = json.dumps({"answer": value}, ensure_ascii=False)
    result = complete(service, monkeypatch, answer(encoded))
    only, = stream(service, monkeypatch, fragment(encoded, "stop") + DONE)
    failure = json.loads(only[6:])
    assert (result.status, "choices" in result.body, set(failure), failure["error"]["message"],
            result.body["error"]["message"]) == (502, False, {"error"}, "blank serial answer", "blank serial answer")


def test_answer_finishes_before_report_without_inventing_usage(service, monkeypatch):
    value = " \t서울\n"
    encoded = json.dumps({"answer": value}, ensure_ascii=False)
    chunks = stream(service, monkeypatch, fragment(encoded, "stop", reasoning_content="ok") + DONE)
    parsed = [json.loads(chunk[6:]) for chunk in chunks[:-1]]
    data, finish, report = parsed
    choice, = data["choices"]
    answer = {"role": "assistant", "content": value, "reasoning_content": "ok"}
    terminal = [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    assert (choice["delta"], choice["finish_reason"], finish["choices"], report["choices"],
            [item.get("usage") for item in parsed], chunks[-1]) == (answer, None, terminal, [], [None] * 3, DONE)


@pytest.mark.parametrize("wire", [
    fragment(CALL, "stop"), fragment(CALL) + DONE, fragment(CALL, "length") + DONE,
    fragment(CALL, "stop") + fragment("") + DONE, fragment(CALL, "stop") + event(error={"message": "cut"}),
    fragment("broken", "stop") + DONE, fragment(CALL, "stop", tool_calls=[{}]) + DONE,
])
def test_bad_stream_releases_neither_encoded_text_nor_call(service, monkeypatch, wire):
    only, = stream(service, monkeypatch, wire)
    assert set(json.loads(only[6:])) == {"error"}


def test_stop_cannot_target_an_encoded_field(service):
    reply = service.preview(body(service, stop=["{"]))
    assert (reply.status, reply.body["error"]["param"]) == (400, "stop")


def test_mixed_error_never_exposes_a_call(service, monkeypatch):
    choice = {"index": 0, "delta": {"tool_calls": [{"function": {"name": "unvalidated"}}]}}
    wire = event(error={"message": "failed"}, choices=[choice]) + DONE
    only, = stream(service, monkeypatch, wire)
    assert (set(json.loads(only[6:])), b"unvalidated" in only) == ({"error"}, False)


@pytest.mark.parametrize("wire", [
    fragment(CALL, "stop") + event(choices=[], id="other", usage={}),
    fragment(CALL, "stop") + event(choices=[], usage={}) * 2,
    fragment(5, "stop"), fragment(CALL, "stop", role="user"),
])
def test_bad_metadata_prevents_release(service, monkeypatch, wire):
    only, = stream(service, monkeypatch, wire + DONE)
    assert set(json.loads(only[6:])) == {"error"}


def test_engine_error_outweighs_a_well_formed_call(service, monkeypatch):
    response = {**answer(CALL), "error": {"message": "failed"}}
    reply = complete(service, monkeypatch, response)
    assert (reply.status, set(reply.body), CALL in str(reply.body)) == (502, {"error"}, False)


def test_nontext_reasoning_blocks_a_serial_call(service, monkeypatch):
    reply = complete(service, monkeypatch, answer(CALL, reasoning_content=42))
    assert (reply.status, set(reply.body)) == (502, {"error"})


def test_duplicate_finish_cannot_release_a_serial_call(service, monkeypatch):
    data = fragment(CALL, "stop").replace(b'"finish_reason":', b'"finish_reason":"length","finish_reason":')
    only, = stream(service, monkeypatch, data + DONE)
    assert set(json.loads(only[6:])) == {"error"}
