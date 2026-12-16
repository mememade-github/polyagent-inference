"""Chat Completions over one plan: resolve, send, report (ARCHITECTURE.md sections 7 and 8)."""
from __future__ import annotations

import json
import urllib.error
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, replace
from http.client import HTTPException
from typing import Generator, Iterable, Iterator, Mapping

from ..core.engine import ChatRequest, Engine
from ..core.plan import Plan, RequestRejected
from ..core.primitives import ToolCalls
from ..core.request import RequestResolver, Resolution
from ..engines.common import RESPONSE_KEYS
from ..engines.tool_grammar import selected
from ..http import (DONE_MARK, EVENT_PREFIX, OK_STATUS, Ending, EventStream, decoded, destination, open_stream,
                    request_json, unfinished_choices)
from .bounds import ImageSlots, ImagesInFlight, check_bounds
from .normalize import normalize
from .ops import OUTPUT_CHECKS
from .serial_tools import decode_choice, serial_stream
from .tool_results import InvalidCall, ToolResults, checked_tools

MESSAGE_CHARACTERS = 500
COMPLETIONS_PATH = "/v1/chat/completions"
REJECTED_STATUS = 400
ENGINE_FAILURE_STATUS = 502
# vLLM 0.35.0rc1.dev499+gf07ca0633 answered a request they refused with this
# status (ARCHITECTURE.md section 8; knowledge/api/chat-completions.md).
ENGINE_REFUSAL_STATUS = 400
IMAGES_IN_FLIGHT_STATUS = 429
# The vLLM build encoded about one image at the pixel cap per second (ARCHITECTURE.md section 13, D35).
RETRY_AFTER_SECONDS = "1"
STREAM_ENDED_EARLY = "engine_stream_ended_early"
DEVELOPER = "developer"
SYSTEM = "system"


@dataclass(frozen=True)
class Reply:
    status: int
    headers: dict
    body: object            # a JSON body, or `Events`


def error_reply(status: int, code: str, reasons: list[str], param: str | None = None) -> Reply:
    kind = "engine_error" if status == ENGINE_FAILURE_STATUS else "invalid_request_error"
    error = {"message": "; ".join(reasons), "type": kind, "param": param, "code": code,
             "polyagent": {"reasons": list(reasons)}}
    return Reply(status, {}, {"error": error})


def rejection_reply(rejected: RequestRejected) -> Reply:
    return error_reply(REJECTED_STATUS, rejected.code, rejected.reasons, rejected.param)


def images_in_flight_reply(busy: ImagesInFlight) -> Reply:
    refused = error_reply(IMAGES_IN_FLIGHT_STATUS, "images_in_flight", [str(busy)], "messages")
    return Reply(refused.status, {"Retry-After": RETRY_AFTER_SECONDS}, refused.body)


def engine_failure_reply(status: int, answer: object) -> Reply:
    """An engine 400 refused the caller's request: 400 with the engine's message. Any other status is 502."""
    message = engine_message(answer)
    if status == ENGINE_REFUSAL_STATUS:
        return error_reply(status, "engine_rejected", [f"the engine rejected the request: {message}"])
    return error_reply(ENGINE_FAILURE_STATUS, "engine_failure", [f"the engine answered HTTP {status}: {message}"])


def engine_message(answer: object) -> str:
    """Read a nested or top-level error message, falling back to bounded body text."""
    body = answer if isinstance(answer, dict) else {}
    error = body.get("error") if isinstance(body.get("error"), dict) else body
    if error.get("message"):
        return str(error["message"])
    return str(answer)[:MESSAGE_CHARACTERS]


def engine_transport_failure(problem: Exception) -> Reply:
    return error_reply(ENGINE_FAILURE_STATUS, "engine_failure", [f"could not read the engine response: {problem}"])


def invalid_call(problem: InvalidCall) -> Reply:
    return error_reply(ENGINE_FAILURE_STATUS, "invalid_tool_call", [str(problem)], "tools")


class Events:
    """A stream's server-sent events. Closing them also closes the engine response and releases the image slot,
    even if the caller left before the first event."""

    def __init__(self, events: Generator[bytes, None, None], held: ExitStack):
        self._events = events
        self._held = held

    def __iter__(self) -> Iterator[bytes]:
        return self._events

    def close(self) -> None:
        self._events.close()
        self._held.close()


@dataclass(frozen=True)
class Prepared:
    """One request, resolved and ready to send."""

    resolution: Resolution
    engine_body: dict
    wants_json: bool
    images: int
    caller_notes: tuple[dict, ...] = ()     # report entries about the request that no primitive carries
    checked_tools: ToolCalls | None = None

    def chunks(self, stream: EventStream) -> Iterable[dict]:
        if not self.checked_tools:
            return stream
        results = ToolResults(self.checked_tools)
        if selected(self.resolution.lowerings()):
            return serial_stream(stream, self.resolution, results)
        return results.checked_stream(stream)

    def header(self) -> dict:
        marks = [f"{entry['technique']}={entry.get('realization', 'off')}" for entry in self.resolution.applied]
        return {"X-Polyagent-Applied": "; ".join(marks)}


class Output:
    """Text and tool arguments from one choice, in generation order."""

    def __init__(self):
        self._parts: list[str] = []
        self._has_tool_calls = False

    def add(self, part: Mapping[str, object]) -> None:
        self._parts.append(part.get("content") or "")
        calls = part.get("tool_calls")
        if calls:
            self._has_tool_calls = True
            self._parts.extend((call.get("function") or {}).get("arguments") or "" for call in calls)

    def checks(self, prepared: Prepared) -> list[dict]:
        text = "".join(self._parts)
        checks = [OUTPUT_CHECKS[check.op](dict(check.params), text) for check in prepared.resolution.gateway]
        if prepared.wants_json and not self._has_tool_calls:
            checks.append(json_check(text))
        return checks


class ChoiceOutputs:
    def __init__(self):
        self._by_index: dict[int, Output] = defaultdict(Output)

    def collect(self, choices: Iterable[Mapping[str, object]], part: str) -> None:
        for choice in choices:
            self._by_index[choice.get("index", 0)].add(choice.get(part) or {})

    def checks(self, prepared: Prepared) -> list[dict]:
        if len(self._by_index) <= 1:
            return next(iter(self._by_index.values()), Output()).checks(prepared)
        return [{**check, "index": index} for index, output in sorted(self._by_index.items())
                for check in output.checks(prepared)]


def json_check(content: str) -> dict:
    try:
        json.loads(content)
    except ValueError:
        return {"check": "json_parse", "passed": False}
    return {"check": "json_parse", "passed": True}


class ChatService:
    def __init__(self, plan: Plan, engine: Engine, base_url: str):
        self.plan = plan
        self.engine = engine
        self.url = destination(base_url.rstrip("/") + COMPLETIONS_PATH, engine.bearer_env)
        self._resolver = RequestResolver(plan, engine)
        self._images = ImageSlots(plan.image_input.in_flight if plan.image_input else 0)

    def preview(self, body: object) -> Reply:
        """Resolve a single chat request without acquiring capacity or contacting the engine."""
        try:
            prepared = self._prepare(body)
        except RequestRejected as rejected:
            return rejection_reply(rejected)
        return Reply(OK_STATUS, prepared.header(), self._decisions(prepared))

    def complete(self, body: object) -> Reply:
        """A non-streaming request. A request with images holds its place until the engine has answered."""
        try:
            prepared = self._prepare(body)
            status, raw = self._send(prepared)
        except RequestRejected as rejected:
            return rejection_reply(rejected)
        except ImagesInFlight as busy:
            return images_in_flight_reply(busy)
        except (OSError, HTTPException, UnicodeDecodeError) as problem:
            return engine_transport_failure(problem)
        if status != OK_STATUS:
            return engine_failure_reply(status, raw)
        problem = unfinished_choices(raw, prepared.engine_body.get("n", 1))
        if problem or raw.get("error") is not None:
            return error_reply(ENGINE_FAILURE_STATUS, "engine_failure", [problem or "error in completion"])
        try:
            return self._answer(prepared, raw)
        except InvalidCall as problem:
            return invalid_call(problem)

    def _send(self, prepared: Prepared) -> tuple[int, object]:
        with self._images.take(prepared.images):
            return request_json("POST", self.url, prepared.engine_body)

    def _answer(self, prepared: Prepared, raw: dict) -> Reply:
        payload = self.engine.read_response(raw)
        payload["model"] = self.name()
        if selected(prepared.resolution.lowerings()):
            payload["choices"] = [decode_choice(payload["choices"], prepared.resolution)]
        if prepared.checked_tools:
            results = ToolResults(prepared.checked_tools)
            results.collect(payload["choices"], "message")
            results.check()
        outputs = ChoiceOutputs()
        outputs.collect(payload["choices"], "message")
        payload["polyagent"] = self._report(prepared, outputs)
        return Reply(OK_STATUS, prepared.header(), payload)

    def stream(self, body: object) -> Reply:
        """A streaming request. The report arrives in the last chunk before `[DONE]`. A request with images holds its
        place until the engine stream ends or the caller disconnects."""
        try:
            prepared = self._prepare(body)
            held = self._images.take(prepared.images)
        except RequestRejected as rejected:
            return rejection_reply(rejected)
        except ImagesInFlight as busy:
            return images_in_flight_reply(busy)
        with held:
            try:
                return self._open(prepared, held)
            except (OSError, HTTPException) as problem:
                return engine_transport_failure(problem)

    def _open(self, prepared: Prepared, held: ExitStack) -> Reply:
        """The engine's stream. Once it is open the events take over `held`, which then closes the engine response
        before it releases the place; a failure to open leaves `held` to the caller, which releases it at once."""
        try:
            response = open_stream(self.url, prepared.engine_body)
        except urllib.error.HTTPError as failure:
            with failure:
                return engine_failure_reply(failure.code, decoded(failure.read().decode("utf-8", "replace")))
        held.callback(response.close)
        kept = held.pop_all()
        return Reply(OK_STATUS, prepared.header(), Events(self._events(response, prepared, kept), kept))

    def name(self) -> str:
        """The model name callers use for this profile."""
        return self.plan.profile.name

    def _prepare(self, body: object) -> Prepared:
        normalized = normalize(body)
        images = check_bounds(normalized.request.messages, normalized.caller, self.plan)
        request, notes = self._roles_for_engine(normalized.request)
        resolution, engine_body = self._resolver.resolve(normalized.caller, normalized.switched_off, request)
        wants_json = any(caller_field.name == "response_format" for caller_field in normalized.caller)
        return Prepared(resolution, engine_body, wants_json, images, notes, checked_tools(resolution))

    def _roles_for_engine(self, request: ChatRequest) -> tuple[ChatRequest, tuple[dict, ...]]:
        """`developer` messages as `system` ones for a release that does not render them, with a report entry."""
        if self.engine.renders_developer() or all(message["role"] != DEVELOPER for message in request.messages):
            return request, ()
        messages = tuple({**message, "role": SYSTEM} if message["role"] == DEVELOPER else message
                         for message in request.messages)
        note = {"field": "messages", "role": DEVELOPER, "sent_as": SYSTEM,
                "reason": f"{self.engine.name} {self.engine.release} does not render the developer role"}
        return replace(request, messages=messages), (note,)

    def _report(self, prepared: Prepared, outputs: ChoiceOutputs) -> dict:
        return {**self._decisions(prepared), "checks": outputs.checks(prepared)}

    def _decisions(self, prepared: Prepared) -> dict:
        resolution = prepared.resolution
        return {
            "profile": self.name(),
            "engine": {"name": self.engine.name, "release": self.engine.release},
            "applied": resolution.applied,
            "caller": [*resolution.caller, *prepared.caller_notes],
            "sampling": resolution.sampling,
        }

    def _events(self, response, prepared: Prepared, held: ExitStack) -> Iterator[bytes]:
        """Relay deltas per choice and release the engine response before telling the caller the stream ended."""
        try:
            stream = EventStream(response, prepared.engine_body.get("n", 1))
            yield from self._relay(stream, prepared, held)
        except InvalidCall as problem:
            yield _event(invalid_call(problem).body)

    def _relay(self, stream: EventStream, prepared: Prepared, held: ExitStack) -> Iterator[bytes]:
        outputs = ChoiceOutputs()
        last: dict = {}
        chunks = prepared.chunks(stream)
        with held:
            for chunk in chunks:
                last = self._standard_chunk(chunk)
                outputs.collect(last.get("choices", ()), "delta")
                yield _event(last)
        yield from self._ending(stream.ending, prepared, outputs, last)

    def _ending(self, ending: Ending, prepared: Prepared, outputs: ChoiceOutputs, last: dict) -> Iterator[bytes]:
        """A complete stream gets a final chunk with the report, then `[DONE]`. Only the error field of an engine error
        event is relayed; any other early end gets one error event of the gateway's. Neither is followed by `[DONE]`."""
        if ending.error is not None:
            yield _event({"error": ending.error["error"]})
            return
        report = self._report(prepared, outputs)
        problem = ending.problem()
        if problem:
            yield _event(stream_failure(problem, report["checks"]))
            return
        final = {"id": last.get("id"), "object": "chat.completion.chunk", "created": last.get("created"),
                 "model": self.name(), "choices": [], "polyagent": report}
        yield _event(final)
        yield f"{EVENT_PREFIX} {DONE_MARK}\n\n".encode("utf-8")

    def _standard_chunk(self, chunk: dict) -> dict:
        read = self.engine.read_chunk(chunk)
        standard = {key: read[key] for key in RESPONSE_KEYS if key in read}
        standard["model"] = self.name()
        return standard


def stream_failure(problem: str, checks: list[dict]) -> dict:
    """The error event of a stream that ended before it was complete, with what the checks counted until then."""
    error = error_reply(ENGINE_FAILURE_STATUS, STREAM_ENDED_EARLY, [f"the engine stream ended early: {problem}"])
    error.body["error"]["polyagent"]["checks"] = checks
    return error.body


def _event(chunk: dict) -> bytes:
    return f"{EVENT_PREFIX} {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
