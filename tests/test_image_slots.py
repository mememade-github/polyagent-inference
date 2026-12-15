"""The bound on requests with images in flight at once (`serving.images.in_flight`): refusal with 429, text never
refused, and the place released however a request ends (ARCHITECTURE.md section 7)."""
import io
import json
import urllib.error

import pytest

from polyagent_inference import cli
from polyagent_inference.api import chat
from polyagent_inference.api.chat import COMPLETIONS_PATH, ChatService
from polyagent_inference.api.server import Gateway, GatewayHandler
from polyagent_inference.engines.vllm.adapter import VLLM
from test_images import BUILD, ENGINE_ANSWER, IMAGE, IMAGES, TEXT, vllm_plan

CHUNK = {"id": "c1", "object": "chat.completion.chunk", "created": 1,
         "choices": [{"index": 0, "delta": {"content": "red"}, "finish_reason": "stop"}]}
STREAM = f"data: {json.dumps(CHUNK)}\n\ndata: [DONE]\n\n".encode("utf-8")


class CutStream(io.BytesIO):
    """An engine stream that fails after its first chunk."""

    def __iter__(self):
        yield f"data: {json.dumps(CHUNK)}\n".encode("utf-8")
        raise OSError("connection reset by the engine")


@pytest.fixture
def engine(monkeypatch):
    """Every request the engine received; it answers, and streams `STREAM` unless a test changes `opens`."""
    received = []
    opens = {"stream": lambda: io.BytesIO(STREAM)}

    def answer(method, url, request=None, timeout=600):
        received.append(request)
        return 200, ENGINE_ANSWER

    def open_stream(url, body, timeout=600):
        received.append(body)
        return opens["stream"]()

    monkeypatch.setattr(chat, "request_json", answer)
    monkeypatch.setattr(chat, "open_stream", open_stream)
    return received, opens


@pytest.fixture
def gateway(tmp_path):
    """The vision plan with one place for requests with images (`IMAGES`)."""
    plan = vllm_plan(tmp_path, IMAGES)
    return Gateway({"thinker-chat": ChatService(plan, VLLM(BUILD), "http://engine.invalid:8000")})


def post(gateway, *parts, stream=False):
    request = {"model": "thinker-chat", "stream": stream, "messages": [{"role": "user", "content": list(parts)}]}
    return gateway.post(COMPLETIONS_PATH, json.dumps(request).encode("utf-8"))


@pytest.fixture
def held(gateway, engine):
    """One image stream open and not yet read: it holds the only place."""
    return post(gateway, IMAGE, TEXT, stream=True)


def test_an_image_request_over_the_limit_is_refused_with_429_before_the_engine(gateway, engine, held):
    received, _ = engine
    reply = post(gateway, IMAGE, TEXT)
    assert (reply.status, len(received)) == (429, 1)


def test_the_refusal_names_the_limit(gateway, held):
    message = post(gateway, IMAGE, TEXT).body["error"]["message"]
    assert message.startswith("1 requests with images are in flight, this profile's limit (serving.images.in_flight)")


def test_the_refusal_says_when_to_retry(gateway, held):
    assert post(gateway, IMAGE, TEXT).headers == {"Retry-After": "1"}


def test_a_streamed_image_request_over_the_limit_is_refused_too(gateway, held):
    assert post(gateway, IMAGE, TEXT, stream=True).status == 429


def test_a_text_request_is_served_while_the_places_are_taken(gateway, held):
    assert post(gateway, TEXT).status == 200


def test_a_stream_read_to_its_end_releases_its_place(gateway, held):
    list(held.body)
    assert post(gateway, IMAGE, TEXT).status == 200


def test_an_image_can_follow_the_done_event_immediately(gateway, held):
    events = iter(held.body)
    next(event for event in events if event.strip() == b"data: [DONE]")
    assert post(gateway, IMAGE, TEXT).status == 200


def test_a_stream_closed_before_its_first_event_releases_its_place(gateway, held):
    held.body.close()
    assert post(gateway, IMAGE, TEXT).status == 200


def test_a_stream_closed_after_its_first_event_releases_its_place(gateway, held):
    next(iter(held.body))
    held.body.close()
    assert post(gateway, IMAGE, TEXT).status == 200


def test_an_engine_failure_inside_a_stream_releases_its_place(gateway, engine):
    engine[1]["stream"] = lambda: CutStream()
    list(post(gateway, IMAGE, TEXT, stream=True).body)
    assert post(gateway, IMAGE, TEXT).status == 200


def test_an_engine_that_refuses_to_open_a_stream_releases_the_place(gateway, engine):
    def refuse():
        raise urllib.error.HTTPError("http://engine.invalid", 503, "busy", {}, io.BytesIO(b"{}"))

    engine[1]["stream"] = refuse
    post(gateway, IMAGE, TEXT, stream=True)
    assert post(gateway, IMAGE, TEXT).status == 200


def test_a_finished_answer_releases_its_place(gateway, engine):
    post(gateway, IMAGE, TEXT)
    assert post(gateway, IMAGE, TEXT).status == 200


def test_an_unreachable_engine_releases_the_place(gateway, engine, monkeypatch):
    def unreachable(method, url, request=None, timeout=600):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(chat, "request_json", unreachable)
    post(gateway, IMAGE, TEXT)
    monkeypatch.setattr(chat, "request_json", lambda *arguments, **options: (200, ENGINE_ANSWER))
    assert post(gateway, IMAGE, TEXT).status == 200


# Closing the events closes the engine response itself, not when the garbage collector reaches it.

class EngineStream:
    """An engine stream that stays open until `close`, whatever holds it, and counts the streams open with it."""

    def __init__(self, opened: list):
        self._opened = opened
        self._lines = iter(STREAM.splitlines(keepends=True))
        opened.append(self)

    def __iter__(self):
        return self._lines

    def close(self):
        if self in self._opened:
            self._opened.remove(self)


@pytest.fixture
def opened(engine):
    """The engine streams open at this moment."""
    streams = []
    engine[1]["stream"] = lambda: EngineStream(streams)
    return streams


def test_closing_an_image_stream_before_its_first_event_closes_the_engine_response(gateway, opened):
    post(gateway, IMAGE, TEXT, stream=True).body.close()
    assert opened == []


def test_closing_an_image_stream_after_its_first_event_closes_the_engine_response(gateway, opened):
    events = post(gateway, IMAGE, TEXT, stream=True).body
    next(iter(events))
    events.close()
    assert opened == []


def test_closing_a_text_stream_before_its_first_event_closes_the_engine_response(gateway, opened):
    post(gateway, TEXT, stream=True).body.close()
    assert opened == []


def test_the_next_image_stream_finds_no_other_engine_response_open(gateway, opened):
    post(gateway, IMAGE, TEXT, stream=True).body.close()
    post(gateway, IMAGE, TEXT, stream=True)
    assert len(opened) == 1


# The server closes the events when the caller has gone.

class GoneCaller:
    def write(self, data):
        raise BrokenPipeError("the caller has gone")

    def flush(self):
        """Nothing to flush."""


def test_the_server_closes_the_events_when_the_caller_has_gone(gateway, held, monkeypatch, capsys):
    handler = GatewayHandler.__new__(GatewayHandler)
    handler.wfile = GoneCaller()
    monkeypatch.setattr(handler, "_start", lambda reply, headers: None, raising=False)
    handler._send_events(held)
    assert "client disconnected" in capsys.readouterr().err
    assert post(gateway, IMAGE, TEXT).status == 200


# `measure --image` stays within the limit.

VISION = "qwen4-rtx5090-dedicated-vision-chat"
TEXT_ONLY = "qwen4-rtx5090-dedicated-chat"


def measure_error(capsys, profile: str, concurrency: str) -> str:
    cli.main(["measure", profile, "--url", "http://gateway.invalid", "--model", "m", "--image", "64x64",
              "--concurrency", concurrency, "--requests", "3", "--no-warmup"])
    return capsys.readouterr().err


def test_measure_image_above_the_limit_is_refused_before_anything_is_sent(capsys):
    error = measure_error(capsys, VISION, "1,3")
    assert f"concurrency 3 exceeds 1, the limit of requests with images in flight of profile {VISION}" in error


def test_measure_image_on_a_text_only_profile_is_refused(capsys):
    assert "exceeds 0, the limit of requests with images in flight" in measure_error(capsys, TEXT_ONLY, "1")
