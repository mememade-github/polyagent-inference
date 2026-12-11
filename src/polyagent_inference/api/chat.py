"""Chat Completions over one plan: resolve, send, report (ARCHITECTURE.md sections 7 and 8)."""
from __future__ import annotations

import json
import urllib.error
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import Generator, Iterable, Iterator, Mapping

from ..core.engine import ChatRequest, Engine
from ..core.plan import Plan, RequestRejected
from ..core.request import RequestResolver, Resolution
from ..engines.common import RESPONSE_KEYS
from ..http import DONE_MARK, EVENT_PREFIX, OK_STATUS, Ending, EventStream, decoded, open_stream, request_json
from .bounds import ImageSlots, ImagesInFlight, check_bounds, image_count
from .normalize import normalize
from .ops import OUTPUT_CHECKS

MESSAGE_CHARACTERS = 500
COMPLETIONS_PATH = "/v1/chat/completions"
REJECTED_STATUS = 400
ENGINE_FAILURE_STATUS = 502
# vLLM 0.35.0rc1.dev499+gf07ca0633, llama.cpp b13043 and SGLang v1.0.0 answered a request they refused with this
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
    """The message of an error body, or the body as text. OpenAI-style bodies hold it under `error`; SGLang 1.0.0
    puts it at the top level (`{"object": "error", "message": ...}`)."""
    body = answer if isinstance(answer, dict) else {}
    error = body.get("error") if isinstance(body.get("error"), dict) else body
    if error.get("message"):
        return str(error["message"])
    return str(answer)[:MESSAGE_CHARACTERS]


def engine_unreachable_reply(problem: OSError) -> Reply:
    return error_reply(ENGINE_FAILURE_STATUS, "engine_failure", [f"the engine could not be reached: {problem}"])


class Events:
    """A stream's server-sent events. They hold the engine response, and the request's place among those with images,
    until they end or are closed; the server closes them after the last event and when the caller has gone, started
    or not. Closing closes the engine response itself, so the engine stops before the place is released."""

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

    def header(self) -> dict:
        marks = [f"{entry['technique']}={entry.get('realization', 'off')}" for entry in self.resolution.applied]
        return {"X-Polyagent-Applied": "; ".join(marks)}


def checked_text(part: Mapping[str, object]) -> str:
    """What the output checks read in a message or a delta: the content and the arguments of every tool call, which
    the engine generates under the same token mask."""
    calls = part.get("tool_calls") or ()
    arguments = [(call.get("function") or {}).get("arguments") or "" for call in calls]
    return "".join([part.get("content") or "", *arguments])


@dataclass
class Output:
    """One choice's answer as the report reads it: its text, and what the output checks read (`checked_text`)."""

    content: str = ""
    checked: str = ""

    def add(self, part: Mapping[str, object]) -> None:
        self.content += part.get("content") or ""
        self.checked += checked_text(part)


def collect(outputs: dict[int, Output], choices: Iterable[Mapping[str, object]], part: str) -> None:
    """Add each choice's `message` or `delta` to the output of its index."""
    for choice in choices:
        outputs.setdefault(choice.get("index", 0), Output()).add(choice.get(part) or {})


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
        self.url = base_url.rstrip("/") + COMPLETIONS_PATH
        self._resolver = RequestResolver(plan, engine)
        self._images = ImageSlots(plan.image_input.in_flight if plan.image_input else 0)

    def complete(self, body: object) -> Reply:
        """A non-streaming request. A request with images holds its place until the engine has answered."""
        try:
            prepared = self._prepare(body)
            status, raw = self._send(prepared)
        except RequestRejected as rejected:
            return rejection_reply(rejected)
        except ImagesInFlight as busy:
            return images_in_flight_reply(busy)
        except OSError as problem:
            return engine_unreachable_reply(problem)
        if status != OK_STATUS or not isinstance(raw, dict) or not raw.get("choices"):
            return engine_failure_reply(status, raw)
        return self._answer(prepared, raw)

    def _send(self, prepared: Prepared) -> tuple[int, object]:
        with self._images.take(prepared.images):
            return request_json("POST", self.url, prepared.engine_body)

    def _answer(self, prepared: Prepared, raw: dict) -> Reply:
        payload = self.engine.read_response(raw)
        payload["model"] = self.name()
        outputs: dict[int, Output] = {}
        collect(outputs, payload["choices"], "message")
        payload["polyagent"] = self._report(prepared, outputs)
        return Reply(OK_STATUS, prepared.header(), payload)

    def stream(self, body: object) -> Reply:
        """A streaming request. The report arrives in the last chunk before `[DONE]`. A request with images holds its
        place until the events end or are closed: the last chunk sent, an engine failure, or the caller gone."""
        try:
            prepared = self._prepare(body)
            held = self._images.take(prepared.images)
        except RequestRejected as rejected:
            return rejection_reply(rejected)
        except ImagesInFlight as busy:
            return images_in_flight_reply(busy)
        with held:
            return self._open(prepared, held)

    def _open(self, prepared: Prepared, held: ExitStack) -> Reply:
        """The engine's stream. Once it is open the events take over `held`, which then closes the engine response
        before it releases the place; a failure to open leaves `held` to the caller, which releases it at once."""
        try:
            response = open_stream(self.url, prepared.engine_body)
        except urllib.error.HTTPError as failure:
            return engine_failure_reply(failure.code, decoded(failure.read().decode("utf-8", "replace")))
        except OSError as problem:
            return engine_unreachable_reply(problem)
        held.callback(response.close)
        kept = held.pop_all()
        return Reply(OK_STATUS, prepared.header(), Events(self._events(response, prepared, kept), kept))

    def name(self) -> str:
        """The model name callers use for this profile."""
        return self.plan.profile.name

    def _prepare(self, body: object) -> Prepared:
        normalized = normalize(body)
        check_bounds(normalized.request.messages, normalized.caller, self.plan)
        resolution = self._resolver.resolve(normalized.caller, normalized.switched_off)
        request, notes = self._roles_for_engine(normalized.request)
        engine_body = self.engine.build_request(request, resolution.lowerings())
        wants_json = any(caller_field.name == "response_format" for caller_field in normalized.caller)
        return Prepared(resolution, engine_body, wants_json, image_count(request.messages), notes)

    def _roles_for_engine(self, request: ChatRequest) -> tuple[ChatRequest, tuple[dict, ...]]:
        """`developer` messages as `system` ones for a release that does not render them, with a report entry."""
        if self.engine.renders_developer() or all(message["role"] != DEVELOPER for message in request.messages):
            return request, ()
        messages = tuple({**message, "role": SYSTEM} if message["role"] == DEVELOPER else message
                         for message in request.messages)
        note = {"field": "messages", "role": DEVELOPER, "sent_as": SYSTEM,
                "reason": f"{self.engine.name} {self.engine.release} does not render the developer role"}
        return replace(request, messages=messages), (note,)

    def _report(self, prepared: Prepared, outputs: dict[int, Output]) -> dict:
        """The checks run on every choice; with several choices each result names its choice's `index`."""
        resolution = prepared.resolution
        answers = sorted((outputs or {0: Output()}).items())
        several = len(answers) > 1
        checks = [{**check, "index": index} if several else check
                  for index, output in answers for check in self._checks(prepared, output)]
        return {
            "profile": self.name(),
            "engine": {"name": self.engine.name, "release": self.engine.release},
            "applied": resolution.applied,
            "caller": [*resolution.caller, *prepared.caller_notes],
            "sampling": resolution.sampling,
            "checks": checks,
        }

    @staticmethod
    def _checks(prepared: Prepared, output: Output) -> list[dict]:
        checks = [OUTPUT_CHECKS[check.op](dict(check.params), output.checked) for check in prepared.resolution.gateway]
        if prepared.wants_json:
            checks.append(json_check(output.content))
        return checks

    def _events(self, response, prepared: Prepared, held: ExitStack) -> Iterator[bytes]:
        with held:
            yield from self._relay(EventStream(response), prepared)

    def _relay(self, stream: EventStream, prepared: Prepared) -> Iterator[bytes]:
        """Each engine chunk in the standard shape, then how the stream ended. Deltas are gathered per choice
        `index`, so the checks of several choices never mix their text."""
        outputs: dict[int, Output] = {}
        last: dict = {}
        for chunk in stream:
            last = self._standard_chunk(chunk)
            collect(outputs, last.get("choices", ()), "delta")
            yield _event(last)
        yield from self._ending(stream.ending, prepared, outputs, last)

    def _ending(self, ending: Ending, prepared: Prepared, outputs: dict[int, Output], last: dict) -> Iterator[bytes]:
        """A complete stream gets a final chunk with the report, then `[DONE]`. An engine error event is passed on as
        it came; any other early end gets one error event of the gateway's. Neither is followed by `[DONE]`."""
        if ending.error is not None:
            yield _event(ending.error)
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
