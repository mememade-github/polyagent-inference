"""The gateway over the llama.cpp adapter, with the engine's HTTP transport stubbed."""
import http.client as http_client
import io
import json
import threading
import urllib.error

import pytest

from fake_engine import MODEL
from polyagent_inference.api import chat
from polyagent_inference.api.chat import COMPLETIONS_PATH, ChatService
from polyagent_inference.api.normalize import FIELDS
from polyagent_inference.api.ops import OUTPUT_CHECKS
from polyagent_inference.api.server import LISTEN_BACKLOG, Gateway, make_server
from polyagent_inference.http import decoded
from polyagent_inference.core.plan import Catalogue
from polyagent_inference.core.planner import Planner
from polyagent_inference.core.technique import registry
from polyagent_inference.engines.llamacpp.adapter import LlamaCpp
from polyagent_inference.launch.store import Store
from polyagent_inference.profiles.schema import profile_from_dict
from tiny_gguf import HAN_MIDDLE, SPACE_HELLO, write_gguf

PROFILE = {
    "name": "tiny-chat", "model": "tiny", "checkpoint": "q",
    "engine": {"name": "llamacpp", "release": "b13043", "image": "example/llama:b13043"},
    "hardware": {"gpus": 0, "cpus": 2}, "serving": {"context_tokens": 64, "parallel": 1},
    "techniques": [{"use": "script_guard", "params": {"forbid": ["Han"]}, "policy": "optional"},
                   {"use": "sampling_preset", "params": {"task": "chat"}}],
}
HAN_TOKEN = 1
ANSWER = "中a"
ENGINE_ANSWER = {"id": "c1", "object": "chat.completion", "created": 1, "timings": {"predicted_n": 2},
                 "choices": [{"index": 0, "message": {"role": "assistant", "content": ANSWER},
                              "finish_reason": "stop"}]}
STREAM = (b'data: {"id": "c1", "object": "chat.completion.chunk", "created": 1, '
          b'"choices": [{"index": 0, "delta": {"content": "\\u4e2d"}}]}\n\n'
          b'data: {"id": "c1", "object": "chat.completion.chunk", "created": 1, '
          b'"choices": [{"index": 0, "delta": {"content": "a"}, "finish_reason": "stop"}]}\n\n'
          b"data: [DONE]\n\n")
REQUEST = {"model": "tiny-chat", "messages": [{"role": "user", "content": "hi"}], "temperature": 0}


@pytest.fixture
def services(tmp_path):
    store = Store(tmp_path)
    write_gguf(store.checkpoint_path(MODEL.artifacts[0]), ["a", HAN_MIDDLE, SPACE_HELLO])
    engine = LlamaCpp("b13043")
    catalogue = Catalogue(registry(), FIELDS, tuple(OUTPUT_CHECKS))
    plan = Planner(engine, store, catalogue).plan(profile_from_dict(PROFILE), MODEL)
    return {"tiny-chat": ChatService(plan, engine, "http://engine.invalid:8080")}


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
    assert post(gateway).body["polyagent"]["profile"] == "tiny-chat"


def test_report_counts_forbidden_characters_that_got_through(gateway, sent):
    assert post(gateway).body["polyagent"]["checks"] == [{"check": "script_count", "count": 1}]


def test_report_names_the_realization_and_its_evidence(gateway, sent):
    assert post(gateway).body["polyagent"]["applied"][0] == {
        "technique": "script_guard", "realization": "token_mask", "via": "logit_bias",
        "evidence": "probe", "guarantee": "hard"}


def test_header_lists_what_was_applied(gateway, sent):
    assert post(gateway).headers == {"X-Polyagent-Applied": "script_guard=token_mask; sampling_preset=preset"}


def test_header_marks_a_technique_switched_off(gateway, sent):
    reply = post(gateway, {"polyagent": {"techniques": {"script_guard": False}}})
    assert reply.headers["X-Polyagent-Applied"] == "script_guard=off; sampling_preset=preset"


def test_mask_reaches_the_engine_body(gateway, sent):
    post(gateway)
    assert sent[0]["logit_bias"] == [[HAN_TOKEN, False]]


def test_engine_only_fields_are_not_returned(gateway, sent):
    assert "timings" not in post(gateway).body


def test_answer_carries_the_profile_as_model(gateway, sent):
    assert post(gateway).body["model"] == "tiny-chat"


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
    assert post(gateway, {"model": ["tiny-chat"]}).status == 404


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


# Engine answers the caller did not cause, and ones it did.

def test_engine_refusal_keeps_status_400(gateway, monkeypatch):
    monkeypatch.setattr(chat, "request_json", lambda *arguments, **options: (400, {"error": {"message": "too long"}}))
    assert post(gateway).status == 400


def test_engine_refusal_carries_the_engine_message(gateway, monkeypatch):
    monkeypatch.setattr(chat, "request_json", lambda *arguments, **options: (400, {"error": {"message": "too long"}}))
    assert post(gateway).body["error"]["message"] == "the engine rejected the request: too long"


SGLANG_REFUSAL = {"object": "error", "message": "max_completion_tokens is too large: 1000000.",
                  "type": "BadRequestError", "param": None, "code": 400}


def test_engine_refusal_with_a_top_level_message_carries_that_message(gateway, monkeypatch):
    monkeypatch.setattr(chat, "request_json", lambda *arguments, **options: (400, SGLANG_REFUSAL))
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
    assert [model["id"] for model in json.loads(http(server, "GET", "/v1/models")[2])["data"]] == ["tiny-chat"]


def test_plan_page_shows_the_technique_domain(server):
    plans = json.loads(http(server, "GET", "/polyagent/plan")[2])
    assert plans["tiny-chat"]["techniques"]["script_guard"]["domain"] == "quality"


def test_unknown_page_is_404(server):
    assert http(server, "GET", "/nothing")[0] == 404


def status_for_length(port: int, length: str) -> int:
    connection = http_client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.putrequest("POST", COMPLETIONS_PATH)
    connection.putheader("Content-Length", length)
    connection.endheaders()
    status = connection.getresponse().status
    connection.close()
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
