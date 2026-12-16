"""The gateway over the vLLM adapter, with the engine's HTTP transport stubbed."""
import http.client as http_client
import io
import json
import threading
import urllib.error

import pytest

from polyagent_inference.api import chat
from polyagent_inference.api.chat import COMPLETIONS_PATH
from polyagent_inference.api.server import LISTEN_BACKLOG, Gateway, make_server
from polyagent_inference.http import decoded
from thinker import guarded_chat

ANSWER = "中a"
ENGINE_ANSWER = {"id": "c1", "object": "chat.completion", "created": 1, "timings": {"predicted_n": 2},
                 "choices": [{"index": 0, "message": {"role": "assistant", "content": ANSWER},
                              "finish_reason": "stop"}]}
STREAM = (b'data: {"id": "c1", "object": "chat.completion.chunk", "created": 1, '
          b'"choices": [{"index": 0, "delta": {"content": "\\u4e2d"}}]}\n\n'
          b'data: {"id": "c1", "object": "chat.completion.chunk", "created": 1, '
          b'"choices": [{"index": 0, "delta": {"content": "a"}, "finish_reason": "stop"}]}\n\n'
          b"data: [DONE]\n\n")
REQUEST = {"model": "thinker-chat", "messages": [{"role": "user", "content": "hi"}], "temperature": 0}


@pytest.fixture
def services(tmp_path):
    service = guarded_chat(tmp_path, {"use": "sampling_preset", "params": {"task": "chat"}})
    return {"thinker-chat": service}


@pytest.fixture
def gateway(services):
    return Gateway(services)


@pytest.fixture
def sent(monkeypatch):
    """Engine bodies the gateway sent, answered with ENGINE_ANSWER."""
    bodies = []

    def answer(method, url, body=None, timeout=600):
        bodies.append(body)
        return 200, ENGINE_ANSWER

    monkeypatch.setattr(chat, "request_json", answer)
    return bodies


def post(gateway, extra=None):
    return gateway.post(COMPLETIONS_PATH, json.dumps({**REQUEST, **(extra or {})}).encode("utf-8"))


def test_report_names_the_profile(gateway, sent):
    assert post(gateway).body["polyagent"]["profile"] == "thinker-chat"


def test_report_counts_forbidden_characters_that_got_through(gateway, sent):
    assert post(gateway).body["polyagent"]["checks"] == [{"check": "script_count", "count": 1}]


def test_report_names_the_realization_and_its_evidence(gateway, sent):
    assert post(gateway).body["polyagent"]["applied"][0] == {
        "technique": "script_guard", "realization": "token_mask", "via": "plugin:token_mask",
        "evidence": "probe", "guarantee": "hard"}


def test_header_lists_what_was_applied(gateway, sent):
    assert post(gateway).headers == {"X-Polyagent-Applied": "script_guard=token_mask; sampling_preset=preset"}


def test_header_marks_a_technique_switched_off(gateway, sent):
    reply = post(gateway, {"polyagent": {"techniques": {"script_guard": False}}})
    assert reply.headers["X-Polyagent-Applied"] == "script_guard=off; sampling_preset=preset"


def test_mask_reaches_the_engine_body(gateway, sent, services):
    post(gateway)
    assert sent[0]["vllm_xargs"]["polyagent_mask_all"] == [services["thinker-chat"].plan.menu[
        "script_guard"][0].primitives[0].masks[0].key]


def test_engine_only_fields_are_not_returned(gateway, sent):
    assert "timings" not in post(gateway).body


def test_answer_carries_the_profile_as_model(gateway, sent):
    assert post(gateway).body["model"] == "thinker-chat"


def test_engine_error_status_becomes_502(gateway, monkeypatch):
    monkeypatch.setattr(chat, "request_json", lambda *arguments, **options: (500, {"error": "boom"}))
    assert post(gateway).status == 502


def test_unreachable_engine_becomes_502(gateway, monkeypatch):
    def refuse(*arguments, **options):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(chat, "request_json", refuse)
    assert post(gateway).status == 502


def test_rejected_request_is_400(gateway, sent):
    assert post(gateway, {"n": 2}).status == 400


def test_unknown_model_is_404(gateway, sent):
    reply = post(gateway, {"model": "other-chat"})
    assert (reply.status, reply.body["error"]["code"]) == (404, "model_not_found")


@pytest.mark.parametrize("model", [["thinker-chat"], 5, ""])
def test_a_model_that_is_not_a_name_is_400(gateway, sent, model):
    reply = post(gateway, {"model": model})
    assert (reply.status, reply.body["error"]["param"]) == (400, "model")


def test_a_missing_model_is_400(gateway, sent):
    reply = gateway.post(COMPLETIONS_PATH, json.dumps({"messages": REQUEST["messages"]}).encode("utf-8"))
    assert (reply.status, reply.body["error"]["param"]) == (400, "model")


@pytest.fixture
def events(gateway, monkeypatch):
    monkeypatch.setattr(chat, "open_stream", lambda url, body, timeout=600: io.BytesIO(STREAM))
    reply = post(gateway, {"stream": True})
    return [event.decode("utf-8") for event in reply.body]


def test_stream_relays_every_engine_chunk(events):
    assert len(events) == 4


def test_stream_ends_with_done(events):
    assert events[-1] == "data: [DONE]\n\n"


def test_last_stream_chunk_carries_the_report(events):
    final = json.loads(events[-2][len("data:"):])
    assert final["polyagent"]["checks"] == [{"check": "script_count", "count": 1}]


def test_stream_engine_error_becomes_502(gateway, monkeypatch):
    def fail(url, body, timeout=600):
        raise urllib.error.HTTPError(url, 503, "busy", {}, None)

    monkeypatch.setattr(chat, "open_stream", fail)
    assert post(gateway, {"stream": True}).status == 502


@pytest.mark.parametrize("stream", [False, True])
def test_partial_engine_http_body_gets_an_engine_failure(gateway, monkeypatch, stream):
    class PartialBody(io.BytesIO):
        def read(self, *args):
            raise http_client.IncompleteRead(b'{"error":', 17)

    def cut_reply(request, **options):
        raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, PartialBody())

    monkeypatch.setattr(urllib.request, "urlopen", cut_reply)
    reply = post(gateway, {"stream": stream})
    assert (reply.status, reply.body["error"]["code"]) == (502, "engine_failure")


# Engine answers the caller did not cause, and ones it did.

def test_engine_refusal_keeps_status_400(gateway, monkeypatch):
    monkeypatch.setattr(chat, "request_json", lambda *arguments, **options: (400, {"error": {"message": "too long"}}))
    assert post(gateway).status == 400


def test_engine_refusal_carries_the_engine_message(gateway, monkeypatch):
    monkeypatch.setattr(chat, "request_json", lambda *arguments, **options: (400, {"error": {"message": "too long"}}))
    assert post(gateway).body["error"]["message"] == "the engine rejected the request: too long"


TOP_LEVEL_REFUSAL = {"object": "error", "message": "max_completion_tokens is too large: 1000000.",
                  "type": "BadRequestError", "param": None, "code": 400}


def test_engine_refusal_with_a_top_level_message_carries_that_message(gateway, monkeypatch):
    monkeypatch.setattr(chat, "request_json", lambda *arguments, **options: (400, TOP_LEVEL_REFUSAL))
    assert post(gateway).body["error"]["message"] == (
        "the engine rejected the request: max_completion_tokens is too large: 1000000.")


def test_engine_not_found_is_an_engine_failure(gateway, monkeypatch):
    monkeypatch.setattr(chat, "request_json", lambda *arguments, **options: (404, {"error": {"message": "no model"}}))
    reply = post(gateway)
    assert (reply.status, reply.body["error"]["code"]) == (502, "engine_failure")


def test_text_body_of_a_failed_engine_shows_as_text(gateway, monkeypatch):
    monkeypatch.setattr(chat, "request_json", lambda *arguments, **options: (500, decoded("Internal Server Error")))
    assert post(gateway).body["error"]["message"] == "the engine answered HTTP 500: Internal Server Error"


def test_text_parts_are_joined(gateway, sent):
    parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    post(gateway, {"messages": [{"role": "user", "content": parts}]})
    assert sent[0]["messages"] == [{"role": "user", "content": "a\nb"}]


@pytest.mark.parametrize("part", [{"type": "input_audio", "input_audio": {"data": "", "format": "wav"}},
                                  {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA"}},
                                  {"type": "file", "file": {"file_data": "AA"}}])
def test_other_content_parts_are_rejected(gateway, sent, part):
    reply = post(gateway, {"messages": [{"role": "user", "content": [part]}]})
    assert reply.body["error"]["param"] == "messages[0].content[0]"


# The caller's JSON schema request reaches the engine as given (ARCHITECTURE.md section 7).

CALLER_SCHEMA = {"name": "caller_name", "description": "A colour.", "strict": False, "schema": {"type": "object"}}


def test_a_json_schema_reaches_the_engine_as_given(gateway, sent):
    post(gateway, {"response_format": {"type": "json_schema", "json_schema": CALLER_SCHEMA}})
    assert sent[0]["response_format"] == {"type": "json_schema", "json_schema": CALLER_SCHEMA}


def test_an_absent_strict_stays_absent(gateway, sent):
    post(gateway, {"response_format": {"type": "json_schema", "json_schema": {"name": "n", "schema": {}}}})
    assert sent[0]["response_format"]["json_schema"] == {"name": "n", "schema": {}}


def test_a_json_schema_without_a_name_is_refused(gateway, sent):
    reply = post(gateway, {"response_format": {"type": "json_schema", "json_schema": {"schema": {}}}})
    assert (reply.status, reply.body["error"]["param"], sent) == (400, "response_format.json_schema.name", [])


def test_include_usage_that_is_not_a_boolean_is_refused(gateway, sent):
    reply = post(gateway, {"stream": True, "stream_options": {"include_usage": "bad"}})
    assert (reply.status, reply.body["error"]["param"]) == (400, "stream_options.include_usage")


@pytest.mark.parametrize("strict", ["false", 0, 1, []])
def test_schema_strict_is_not_coerced_to_a_boolean(gateway, sent, strict):
    schema = {**CALLER_SCHEMA, "strict": strict}
    reply = post(gateway, {"response_format": {"type": "json_schema", "json_schema": schema}})
    assert (reply.status, reply.body["error"]["param"], sent) == (400, "response_format.json_schema.strict", [])


def test_usage_chunk_requires_a_stream(gateway, sent):
    reply = post(gateway, {"stream_options": {"include_usage": True}})
    assert (reply.status, reply.body["error"]["param"], sent) == (400, "stream_options.include_usage", [])


@pytest.mark.parametrize("bias", [{"01": 4, "1": -30}, {"-1": 1}, {"1_2": 7}, {" 3": 2}])
def test_ambiguous_or_invalid_token_ids_never_reach_an_adapter(gateway, sent, bias):
    reply = post(gateway, {"logit_bias": bias})
    assert (reply.status, reply.body["error"]["param"], sent) == (400, "logit_bias", [])


def test_a_unique_decimal_token_id_is_normalized_once(gateway, sent):
    post(gateway, {"logit_bias": {"002": -30}})
    assert sent[0]["logit_bias"] == {"2": -30}


def test_store_true_is_refused_because_nothing_is_stored(gateway, sent):
    reply = post(gateway, {"store": True})
    assert (reply.status, reply.body["error"]["param"], "nothing is stored" in reply.body["error"]["message"]) == (
        400, "store", True)


@pytest.mark.parametrize("store", [{"store": False}, {"store": None}, {}])
def test_store_false_null_or_absent_is_accepted_and_not_sent(gateway, sent, store):
    assert (post(gateway, store).status, "store" in sent[0]) == (200, False)


@pytest.mark.parametrize("value", [0, 1, "true"])
def test_store_with_other_values_is_refused(gateway, sent, value):
    reply = post(gateway, {"store": value})
    assert (reply.status, reply.body["error"]["param"], "must be false or null" in reply.body["error"]["message"]) == (
        400, "store", True)


# The developer role: passed on to a release that renders it, sent as system to one that does not.

DEVELOPER_MESSAGES = [{"role": "developer", "content": "Be brief."}, {"role": "user", "content": "hi"}]


def test_a_developer_message_passes_to_a_release_that_renders_it(gateway, sent):
    post(gateway, {"messages": DEVELOPER_MESSAGES})
    assert sent[0]["messages"][0]["role"] == "developer"


@pytest.fixture
def no_developer(services, monkeypatch):
    monkeypatch.setattr(services["thinker-chat"].engine, "renders_developer", lambda: False)


def test_a_developer_message_goes_as_system_to_a_release_that_drops_it(gateway, sent, no_developer):
    post(gateway, {"messages": DEVELOPER_MESSAGES})
    assert sent[0]["messages"][0] == {"role": "system", "content": "Be brief."}


def test_the_report_says_a_developer_message_went_as_system(gateway, sent, no_developer):
    caller = post(gateway, {"messages": DEVELOPER_MESSAGES}).body["polyagent"]["caller"]
    assert {"field": "messages", "role": "developer", "sent_as": "system"}.items() <= caller[-1].items()


def test_the_engine_fingerprint_is_passed_on(gateway, monkeypatch):
    answer = {**ENGINE_ANSWER, "system_fingerprint": "test-fingerprint"}
    monkeypatch.setattr(chat, "request_json", lambda *arguments, **options: (200, answer))
    assert post(gateway).body["system_fingerprint"] == "test-fingerprint"


def test_body_that_is_not_an_object_is_400(gateway):
    assert gateway.post(COMPLETIONS_PATH, b"[1]").status == 400


# The HTTP handler, in process on the loopback address.

@pytest.fixture
def server(services):
    running = make_server(services, "127.0.0.1", 0)
    assert running.request_queue_size == LISTEN_BACKLOG
    thread = threading.Thread(target=running.serve_forever, daemon=True)
    thread.start()
    yield running.server_address[1]
    running.shutdown()
    running.server_close()


def http(port: int, method: str, path: str, body: bytes = b"", headers=None):
    connection = http_client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request(method, path, body=body, headers=headers or {})
    response = connection.getresponse()
    answer = (response.status, response.getheaders(), response.read())
    connection.close()
    return answer


def test_health_page_answers_ok(server):
    assert json.loads(http(server, "GET", "/health")[2]) == {"status": "ok"}


def test_models_page_lists_the_profile(server):
    assert [model["id"] for model in json.loads(http(server, "GET", "/v1/models")[2])["data"]] == ["thinker-chat"]


def test_a_model_entry_carries_created(server):
    assert isinstance(json.loads(http(server, "GET", "/v1/models")[2])["data"][0]["created"], int)


def test_a_served_model_has_its_own_page(server):
    assert json.loads(http(server, "GET", "/v1/models/thinker-chat")[2]) == json.loads(
        http(server, "GET", "/v1/models")[2])["data"][0]


def test_a_model_no_profile_serves_has_no_page(server):
    status, _, body = http(server, "GET", "/v1/models/other-chat")
    assert (status, json.loads(body)["error"]["code"]) == (404, "model_not_found")


def test_the_plan_lists_only_the_response_formats_the_request_schema_accepts(server):
    fields = json.loads(http(server, "GET", "/polyagent/plan")[2])["thinker-chat"]["caller_fields"]
    assert [accepted["via"] for accepted in fields["response_format"]] == [
        "response_format [enable_in_reasoning unset]"]


def test_plan_page_shows_the_technique_domain(server):
    plans = json.loads(http(server, "GET", "/polyagent/plan")[2])
    assert plans["thinker-chat"]["techniques"]["script_guard"]["domain"] == "quality"


def test_unknown_page_is_404(server):
    assert http(server, "GET", "/nothing")[0] == 404


def status_for_length(port: int, length: str) -> int:
    status, _, _ = http(port, "POST", COMPLETIONS_PATH, headers={"Content-Length": length})
    return status


def test_negative_content_length_is_400(server):
    assert status_for_length(server, "-5") == 400


def test_superscript_digit_content_length_is_400(server):
    assert status_for_length(server, "\xb2") == 400


def test_chat_over_http_carries_the_applied_header(server, sent):
    status, headers, _ = http(server, "POST", COMPLETIONS_PATH, json.dumps(REQUEST).encode(),
                              {"Content-Type": "application/json"})
    assert dict(headers)["X-Polyagent-Applied"] == "script_guard=token_mask; sampling_preset=preset"


def test_stream_over_http_ends_with_done(server, monkeypatch):
    monkeypatch.setattr(chat, "open_stream", lambda url, body, timeout=600: io.BytesIO(STREAM))
    _, _, data = http(server, "POST", COMPLETIONS_PATH, json.dumps({**REQUEST, "stream": True}).encode())
    assert data.decode().endswith("data: [DONE]\n\n")


def test_switched_off_guard_still_counts_what_got_through(gateway, sent):
    reply = post(gateway, {"polyagent": {"techniques": {"script_guard": False}}})
    assert reply.body["polyagent"]["checks"] == [{"check": "script_count", "count": 1}]


# A stream is complete only with its [DONE] mark and a finish_reason for every choice it opened; otherwise the caller
# gets one error event and no [DONE] (ARCHITECTURE.md sections 7 and 8).

def engine_chunk(index: int = 0, content: str = "a", finish: str | None = None, **extra) -> bytes:
    body = {"id": "c1", "object": "chat.completion.chunk", "created": 1,
            "choices": [{"index": index, "delta": {"content": content}, "finish_reason": finish}], **extra}
    return f"data: {json.dumps(body)}\n\n".encode("utf-8")


USAGE = (b'data: {"id": "c1", "object": "chat.completion.chunk", "created": 1, "choices": [], '
         b'"usage": {"completion_tokens": 2}}\n\n')
DONE = b"data: [DONE]\n\n"
ENGINE_ERROR = {"error": {"message": "engine core died", "type": "InternalServerError", "code": 500}}


def streamed(gateway, monkeypatch, engine_stream: bytes) -> list[str]:
    monkeypatch.setattr(chat, "open_stream", lambda url, body, timeout=600: io.BytesIO(engine_stream))
    return [event.decode("utf-8") for event in post(gateway, {"stream": True}).body]


def last_error(events: list[str]) -> dict:
    return json.loads(events[-1][len("data:"):])["error"]


@pytest.mark.parametrize("engine_stream", [
    engine_chunk(),                                                         # ends after a delta
    engine_chunk() + engine_chunk(finish="stop") + USAGE,                   # ends after usage, before [DONE]
    engine_chunk() + USAGE + DONE,                                          # [DONE] without a finish_reason
    engine_chunk(0, finish="stop") + engine_chunk(1) + DONE,                # one of two choices unfinished
], ids=["after-delta", "after-usage", "done-without-finish", "one-choice-unfinished"])
def test_an_incomplete_stream_ends_with_the_gateways_error_event(gateway, monkeypatch, engine_stream):
    events = streamed(gateway, monkeypatch, engine_stream)
    assert (last_error(events)["code"], DONE.decode() in events) == ("engine_stream_ended_early", False)


def test_the_error_event_carries_what_the_checks_counted(gateway, monkeypatch):
    events = streamed(gateway, monkeypatch, engine_chunk(content="\u4e2d"))
    assert last_error(events)["polyagent"]["checks"] == [{"check": "script_count", "count": 1}]


def test_a_non_object_engine_event_ends_the_stream_with_an_error(gateway, monkeypatch):
    events = streamed(gateway, monkeypatch, engine_chunk() + b"data: 5\n\n" + DONE)
    assert last_error(events)["code"] == "engine_stream_ended_early"


def test_a_null_error_field_on_a_completion_chunk_allows_the_stream_to_finish(gateway, monkeypatch):
    events = streamed(gateway, monkeypatch, engine_chunk(finish="stop", error=None) + DONE)
    assert events[-1] == DONE.decode()


def test_an_engine_error_event_is_passed_on_as_the_last_event(gateway, monkeypatch):
    events = streamed(gateway, monkeypatch, engine_chunk() + f"data: {json.dumps(ENGINE_ERROR)}\n\n".encode() + DONE)
    assert (json.loads(events[-1][len("data:"):]), len(events)) == (ENGINE_ERROR, 2)


def test_a_stream_cut_by_the_connection_ends_with_the_gateways_error_event(gateway, monkeypatch):
    class Cut(io.BytesIO):
        def __iter__(self):
            yield engine_chunk()
            raise ConnectionResetError("reset by peer")

    monkeypatch.setattr(chat, "open_stream", lambda url, body, timeout=600: Cut())
    events = [event.decode("utf-8") for event in post(gateway, {"stream": True}).body]
    assert "reset by peer" in last_error(events)["message"]


def test_a_complete_stream_passes_the_engine_fingerprint(gateway, monkeypatch):
    events = streamed(gateway, monkeypatch, engine_chunk(finish="stop", system_fingerprint="test-fingerprint") + DONE)
    assert json.loads(events[0][len("data:"):])["system_fingerprint"] == "test-fingerprint"


def test_request_plan_matches_generation_without_contacting_engine(gateway, sent):
    text = json.dumps(REQUEST)
    raw = text.encode()
    preview = gateway.post("/polyagent/plan", raw)
    calls = list(sent)
    actual = gateway.post(COMPLETIONS_PATH, raw)
    report = actual.body["polyagent"]
    expected = {key: value for key, value in report.items() if key != "checks"}
    assert (calls, preview) == ([], chat.Reply(200, actual.headers, expected))


def test_request_plan_reuses_combination_rejection(gateway, sent):
    text = json.dumps({**REQUEST, "stream": True, "n": 2})
    raw = text.encode()
    refusal = gateway.post("/polyagent/plan", raw)
    actual = gateway.post(COMPLETIONS_PATH, raw)
    assert (sent, refusal.status, refusal) == ([], 400, actual)


@pytest.mark.parametrize("path", ["/polyagent/plan", COMPLETIONS_PATH])
def test_duplicate_request_keys_are_refused_before_routing(gateway, sent, path):
    raw = json.dumps(REQUEST).replace('"temperature":', '"temperature": 1, "temperature":')
    reply = gateway.post(path, raw.encode())
    assert (reply.status, reply.body["error"]["code"], sent) == (400, "invalid_json", [])


def test_ambiguous_finish_cannot_hide_a_cut(gateway, monkeypatch):
    text = json.dumps(ENGINE_ANSWER).replace('"finish_reason":', '"finish_reason": "length", "finish_reason":')
    monkeypatch.setattr(chat, "request_json", lambda *args: (200, decoded(text)))
    reply = post(gateway)
    assert (reply.status, set(reply.body)) == (502, {"error"})


@pytest.mark.parametrize("bad", [
    {"choices": [None]}, {"choices": [{"index": 0, "message": {"content": "partial"}}]},
    {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
    {"choices": [{"index": 0, "finish_reason": "stop"}]},
    {"choices": [{"index": 0, "message": {"content": 3}, "finish_reason": "stop"}]},
    {"choices": [{"index": 0, "message": {"reasoning": 42}, "finish_reason": "stop"}]},
    {**ENGINE_ANSWER, "error": {"message": "failed"}}, {"choices": ENGINE_ANSWER["choices"] * 2},
])
def test_incomplete_completion_is_an_engine_failure(gateway, monkeypatch, bad):
    monkeypatch.setattr(chat, "request_json", lambda *args: (200, bad))
    response = post(gateway)
    assert (response.status, set(response.body)) == (502, {"error"})


@pytest.mark.parametrize("wire", [
    DONE, USAGE + DONE, b'data: {"choices":[null]}\n\n' + DONE,
    engine_chunk(finish="stop").replace(b'"index": 0', b'"index": 1, "index": 0') + DONE,
    chat._event({"choices": [{"index": 0, "delta": {"reasoning_content": 42}, "finish_reason": "stop"}]}) + DONE,
    engine_chunk(finish="stop") + engine_chunk(content="late") + DONE,
    engine_chunk(index=3, finish="stop") + DONE,
    chat._event({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}) + DONE,
])
def test_no_success_marker_without_exact_finished_choice(gateway, monkeypatch, wire):
    events = streamed(gateway, monkeypatch, wire)
    assert (last_error(events)["code"], DONE.decode() in events) == ("engine_stream_ended_early", False)


def test_unoffered_tool_cannot_escape_in_a_regular_response(gateway, monkeypatch):
    message = {"tool_calls": [{"id": "id", "type": "function", "function": {"name": "read", "arguments": "{}"}}]}
    raw = {"choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}]}
    monkeypatch.setattr(chat, "request_json", lambda *args: (200, raw))
    reply = post(gateway)
    assert (reply.status, reply.body["error"]["code"]) == (502, "invalid_tool_call")


def test_unoffered_tool_cannot_escape_in_a_stream(gateway, monkeypatch):
    delta = {"tool_calls": [{"index": 0, "function": {"name": "read"}}]}
    wire = chat._event({"choices": [{"index": 0, "delta": delta, "finish_reason": "tool_calls"}]})
    only, = streamed(gateway, monkeypatch, wire + DONE)
    assert json.loads(only[6:])["error"]["code"] == "invalid_tool_call"
