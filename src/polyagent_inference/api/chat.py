"""Chat Completions over one plan: resolve, send, report (ARCHITECTURE.md sections 7 and 8)."""
from __future__ import annotations

import json
import urllib.error
from dataclasses import dataclass
from itertools import takewhile
from typing import Iterator

from ..core.engine import Engine
from ..core.plan import Plan, RequestRejected
from ..core.request import RequestResolver, Resolution
from ..engines.common import RESPONSE_KEYS
from ..http import OK_STATUS, decoded, open_stream, request_json
from .normalize import normalize
from .ops import OUTPUT_CHECKS

MESSAGE_CHARACTERS = 500
COMPLETIONS_PATH = "/v1/chat/completions"
EVENT_PREFIX = "data:"
DONE_MARK = "[DONE]"
REJECTED_STATUS = 400
ENGINE_FAILURE_STATUS = 502
# vLLM 0.35.0rc1.dev499+gf07ca0633 and llama.cpp b13043 answered a request they refused with this status
# (ARCHITECTURE.md section 14).
ENGINE_REFUSAL_STATUS = 400


@dataclass(frozen=True)
class Reply:
    status: int
    headers: dict
    body: object            # a JSON body, or an iterator of server-sent events


def error_reply(status: int, code: str, reasons: list[str], param: str | None = None) -> Reply:
    kind = "engine_error" if status == ENGINE_FAILURE_STATUS else "invalid_request_error"
    error = {"message": "; ".join(reasons), "type": kind, "param": param, "code": code,
             "polyagent": {"reasons": list(reasons)}}
    return Reply(status, {}, {"error": error})


def rejection_reply(rejected: RequestRejected) -> Reply:
    return error_reply(REJECTED_STATUS, rejected.code, rejected.reasons, rejected.param)


def engine_failure_reply(status: int, answer: object) -> Reply:
    """An engine 400 refused the caller's request: 400 with the engine's message. Any other status is 502."""
    message = engine_message(answer)
    if status == ENGINE_REFUSAL_STATUS:
        return error_reply(status, "engine_rejected", [f"the engine rejected the request: {message}"])
    return error_reply(ENGINE_FAILURE_STATUS, "engine_failure", [f"the engine answered HTTP {status}: {message}"])


def engine_message(answer: object) -> str:
    """The message of an OpenAI-style error body, or the body as text."""
    error = answer.get("error") if isinstance(answer, dict) else None
    if isinstance(error, dict) and error.get("message"):
        return str(error["message"])
    return str(answer)[:MESSAGE_CHARACTERS]


def engine_unreachable_reply(problem: OSError) -> Reply:
    return error_reply(ENGINE_FAILURE_STATUS, "engine_failure", [f"the engine could not be reached: {problem}"])


@dataclass(frozen=True)
class Prepared:
    """One request, resolved and ready to send."""

    resolution: Resolution
    engine_body: dict
    wants_json: bool

    def header(self) -> dict:
        marks = [f"{entry['technique']}={entry.get('realization', 'off')}" for entry in self.resolution.applied]
        return {"X-Polyagent-Applied": "; ".join(marks)}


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

    def complete(self, body: object) -> Reply:
        """A non-streaming request."""
        try:
            prepared = self._prepare(body)
            status, raw = request_json("POST", self.url, prepared.engine_body)
        except RequestRejected as rejected:
            return rejection_reply(rejected)
        except OSError as problem:
            return engine_unreachable_reply(problem)
        if status != OK_STATUS or not isinstance(raw, dict) or not raw.get("choices"):
            return engine_failure_reply(status, raw)
        return self._answer(prepared, raw)

    def _answer(self, prepared: Prepared, raw: dict) -> Reply:
        payload = self.engine.read_response(raw)
        payload["model"] = self.name()
        content = payload["choices"][0].get("message", {}).get("content") or ""
        payload["polyagent"] = self._report(prepared, content)
        return Reply(OK_STATUS, prepared.header(), payload)

    def stream(self, body: object) -> Reply:
        """A streaming request. The report arrives in the last chunk before `[DONE]`."""
        try:
            prepared = self._prepare(body)
            response = open_stream(self.url, prepared.engine_body)
        except RequestRejected as rejected:
            return rejection_reply(rejected)
        except urllib.error.HTTPError as failure:
            return engine_failure_reply(failure.code, decoded(failure.read().decode("utf-8", "replace")))
        except OSError as problem:
            return engine_unreachable_reply(problem)
        return Reply(OK_STATUS, prepared.header(), self._events(response, prepared))

    def name(self) -> str:
        """The model name callers use for this profile."""
        return self.plan.profile.name

    def _prepare(self, body: object) -> Prepared:
        normalized = normalize(body)
        resolution = self._resolver.resolve(normalized.caller, normalized.switched_off)
        engine_body = self.engine.build_request(normalized.request, resolution.lowerings)
        wants_json = any(caller_field.name == "response_format" for caller_field in normalized.caller)
        return Prepared(resolution, engine_body, wants_json)

    def _report(self, prepared: Prepared, content: str) -> dict:
        resolution = prepared.resolution
        checks = [OUTPUT_CHECKS[check.op](dict(check.params), content) for check in resolution.gateway]
        if prepared.wants_json:
            checks.append(json_check(content))
        return {
            "profile": self.name(),
            "engine": {"name": self.engine.name, "release": self.engine.release},
            "applied": resolution.applied,
            "caller": resolution.caller,
            "sampling": resolution.sampling,
            "checks": checks,
        }

    def _events(self, response, prepared: Prepared) -> Iterator[bytes]:
        with response:
            yield from self._relay(response, prepared)
        yield f"{EVENT_PREFIX} {DONE_MARK}\n\n".encode("utf-8")

    def _relay(self, response, prepared: Prepared) -> Iterator[bytes]:
        """Each engine chunk in the standard shape, then a final chunk with the report."""
        contents: list[str] = []
        last: dict = {}
        for chunk in _chunks(response):
            last = self._standard_chunk(chunk)
            contents += [(choice.get("delta") or {}).get("content") or "" for choice in last.get("choices", ())]
            yield _event(last)
        final = {"id": last.get("id"), "object": "chat.completion.chunk", "created": last.get("created"),
                 "model": self.name(), "choices": [], "polyagent": self._report(prepared, "".join(contents))}
        yield _event(final)

    def _standard_chunk(self, chunk: dict) -> dict:
        read = self.engine.read_chunk(chunk)
        standard = {key: read[key] for key in RESPONSE_KEYS if key in read}
        standard["model"] = self.name()
        return standard


def _chunks(response) -> Iterator[dict]:
    """The JSON chunks of an event stream, up to its `[DONE]` mark."""
    lines = (line.decode("utf-8").strip() for line in response)
    payloads = (line[len(EVENT_PREFIX):].strip() for line in lines if line.startswith(EVENT_PREFIX))
    return (json.loads(payload) for payload in takewhile(lambda payload: payload != DONE_MARK, payloads))


def _event(chunk: dict) -> bytes:
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
