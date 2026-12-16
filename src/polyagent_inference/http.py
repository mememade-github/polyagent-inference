"""Minimal JSON over HTTP with the standard library."""
from __future__ import annotations

import http.client
import json
import os
import urllib.parse
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from itertools import takewhile
from typing import Iterator

RAW_CHARACTERS = 2000
EVENT_PREFIX = "data:"
DONE_MARK = "[DONE]"
JSON_HEADERS = {"Content-Type": "application/json"}
OK_STATUS = 200
TEXT_FIELDS = ("content", "reasoning_content", "reasoning")
# What reading a stream can raise when it is cut: the connection, the chunked framing, or a chunk that is not JSON.
STREAM_FAILURES = (OSError, ValueError, http.client.HTTPException)


@dataclass(frozen=True)
class Authenticated:
    """An operator-selected engine URL and the name of its bearer token variable. Never holds the secret."""

    url: str
    variable: str


def destination(url: str, variable: str | None) -> str | Authenticated:
    if not variable:
        return url
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None:
        raise ValueError("engine authentication needs an HTTP(S) URL without embedded credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("engine authentication does not accept a query or fragment")
    return Authenticated(url, variable)


def bearer_token(variable: str) -> str:
    token = os.environ.get(variable, "")
    if not token or not token.isascii() or not token.isprintable() or " " in token:
        raise ValueError(f"set {variable} to a nonempty printable ASCII token without spaces")
    return token


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open(request: urllib.request.Request, timeout: float):
    if request.has_header("Authorization"):
        direct = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
        return direct.open(request, timeout=timeout)
    return urllib.request.urlopen(request, timeout=timeout)


def _request(method: str, url: str | Authenticated, body: object) -> urllib.request.Request:
    data = None if body is None else json.dumps(body).encode("utf-8")
    if isinstance(url, str):
        return urllib.request.Request(url, data=data, method=method, headers=JSON_HEADERS)
    request = urllib.request.Request(url.url, data=data, method=method, headers=JSON_HEADERS)
    request.add_unredirected_header("Authorization", "Bearer " + bearer_token(url.variable))
    return request


def request_json(method: str, url: str | Authenticated, body: object = None, timeout: float = 600) -> tuple[int, object]:
    """Send a JSON request. Returns the status and the decoded body, or its first characters as text."""
    status, text = _exchange(_request(method, url, body), timeout)
    return status, decoded(text)


def _exchange(request: urllib.request.Request, timeout: float) -> tuple[int, str]:
    try:
        return _read(request, timeout)
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", "replace")


def _read(request: urllib.request.Request, timeout: float) -> tuple[int, str]:
    with _open(request, timeout) as response:
        return response.status, response.read().decode("utf-8")


def _unique_keys(pairs: list) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def parse_json(text: str) -> object:
    """Reject ambiguous fields before a later value can replace an earlier one."""
    return json.loads(text, object_pairs_hook=_unique_keys)


def decoded(text: str) -> object:
    """A JSON body as data; anything else as its first characters."""
    try:
        return parse_json(text)
    except ValueError:
        return text[:RAW_CHARACTERS]


def open_stream(url: str | Authenticated, body: object, timeout: float = 600):
    """Open a streaming POST. The caller iterates the response line by line and closes it."""
    return _open(_request("POST", url, body), timeout)


def _checked_index(choice: object, part: str, expected: int | None) -> int:
    if not isinstance(choice, dict) or not isinstance(choice.get(part), dict):
        raise ValueError(f"expected a choice with a {part} object")
    # A direct single-answer measurement can consume an unnumbered answer. The gateway relays indices.
    index = choice.get("index", 0 if expected is None else None)
    if type(index) is not int or index < 0 or (expected is not None and index >= expected):
        raise ValueError("invalid choice index")
    finish = choice.get("finish_reason")
    if finish is not None and (not isinstance(finish, str) or not finish.strip()):
        raise ValueError("invalid finish_reason")
    if any(not isinstance(choice[part].get(key), (str, type(None))) for key in TEXT_FIELDS):
        raise ValueError("invalid response content")
    return index


def _check_indices(indices: set, expected: int | None) -> str | None:
    if not indices:
        return "the answer holds no choices"
    if expected is not None and indices != set(range(expected)):
        return f"expected {expected} choice(s) starting at index zero"
    return None


@dataclass
class Ending:
    """Track completion of each requested choice and the final `[DONE]` (ARCHITECTURE.md section 7)."""

    expected: int | None = None
    done: bool = False
    error: dict | None = None           # an error event the stream carried; it ends the stream
    broken: str | None = None           # why reading the stream failed
    opened: set = field(default_factory=set)
    finished: set = field(default_factory=set)

    def take(self, chunk: dict) -> None:
        choices = chunk.get("choices", [])
        if not isinstance(choices, list):
            raise ValueError("expected choices to be a list")
        for choice in choices:
            self._take_choice(choice)

    def _take_choice(self, choice: dict) -> None:
        index = _checked_index(choice, "delta", self.expected)
        if index in self.finished:
            raise ValueError("choice data after finish")
        self.opened.add(index)
        if choice.get("finish_reason"):
            self.finished.add(index)

    def problem(self) -> str | None:
        """Why the stream is not a complete answer, or None when it is."""
        if self.error is not None:
            return f"the stream carried an error: {self.error.get('error', self.error)}"
        if self.broken:
            return f"the stream broke: {self.broken}"
        if not self.done:
            return f"the stream ended without its {DONE_MARK} mark"
        unfinished = sorted(self.opened - self.finished)
        if unfinished:
            return f"choice(s) {unfinished} ended without a finish_reason"
        return _check_indices(self.opened, self.expected)


class EventStream:
    """The JSON chunks of a server-sent event stream, up to its `[DONE]` mark or an error event, which is kept in
    `ending` and not yielded; `ending` says how the stream ended."""

    def __init__(self, response, expected: int | None = None):
        self._response = response
        self.ending = Ending(expected)

    def __iter__(self) -> Iterator[dict]:
        try:
            yield from self._chunks()
        except STREAM_FAILURES as problem:
            self.ending.broken = f"{type(problem).__name__}: {problem}"

    def _chunks(self) -> Iterator[dict]:
        return takewhile(lambda chunk: chunk is not None, map(self._chunk, self._payloads()))

    def _chunk(self, payload: str) -> dict | None:
        """The chunk an event carries; None for the `[DONE]` mark or an error event, which end the stream."""
        if payload == DONE_MARK:
            self.ending.done = True
            return None
        chunk = parse_json(payload)
        if not isinstance(chunk, dict):
            raise ValueError("expected a JSON object in the engine event")
        if chunk.get("error") is not None:
            self.ending.error = chunk
            return None
        self.ending.take(chunk)
        return chunk

    def _payloads(self) -> Iterator[str]:
        lines = (line.decode("utf-8").strip() for line in self._response)
        return (line[len(EVENT_PREFIX):].strip() for line in lines if line.startswith(EVENT_PREFIX))


def unfinished_choices(answer: object, expected: int | None = None) -> str | None:
    """Why a non-streamed body is not a complete chat completion, or None when it is: every choice has a message and
    a `finish_reason`."""
    choices = answer.get("choices") if isinstance(answer, dict) else None
    if not isinstance(choices, list) or not choices:
        return "the answer holds no choices"
    try:
        indices = {_checked_index(choice, "message", expected) for choice in choices}
    except ValueError as failure:
        return str(failure)
    if len(indices) != len(choices):
        return "duplicate choice index"
    if any(not choice.get("finish_reason") for choice in choices):
        return "choice without a finish_reason"
    return _check_indices(indices, expected)


def get_object(url: str | Authenticated, timeout: float) -> dict | None:
    """The JSON object a GET returns with status 200, or None for any other answer."""
    status, body = request_json("GET", url, timeout=timeout)
    if status != OK_STATUS or not isinstance(body, dict):
        return None
    return body
