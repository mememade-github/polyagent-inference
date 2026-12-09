"""Minimal JSON over HTTP with the standard library."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from itertools import takewhile
from typing import Iterator

RAW_CHARACTERS = 2000
EVENT_PREFIX = "data:"
DONE_MARK = "[DONE]"
JSON_HEADERS = {"Content-Type": "application/json"}
OK_STATUS = 200


def request_json(method: str, url: str, body: object = None, timeout: float = 600) -> tuple[int, object]:
    """Send a JSON request. Returns the status and the decoded body, or its first characters as text."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    status, text = _exchange(urllib.request.Request(url, data=data, method=method, headers=JSON_HEADERS), timeout)
    return status, decoded(text)


def _exchange(request: urllib.request.Request, timeout: float) -> tuple[int, str]:
    try:
        return _read(request, timeout)
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", "replace")


def _read(request: urllib.request.Request, timeout: float) -> tuple[int, str]:
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, response.read().decode("utf-8")


def decoded(text: str) -> object:
    """A JSON body as data; anything else as its first characters."""
    try:
        return json.loads(text)
    except ValueError:
        return text[:RAW_CHARACTERS]


def open_stream(url: str, body: object, timeout: float = 600):
    """Open a streaming POST. The caller iterates the response line by line and closes it."""
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST", headers=JSON_HEADERS)
    return urllib.request.urlopen(request, timeout=timeout)


def stream_chunks(response) -> Iterator[dict]:
    """The JSON chunks of a server-sent event stream, up to its `[DONE]` mark."""
    lines = (line.decode("utf-8").strip() for line in response)
    payloads = (line[len(EVENT_PREFIX):].strip() for line in lines if line.startswith(EVENT_PREFIX))
    return (json.loads(payload) for payload in takewhile(lambda payload: payload != DONE_MARK, payloads))


def get_object(url: str, timeout: float) -> dict | None:
    """The JSON object a GET returns with status 200, or None for any other answer."""
    status, body = request_json("GET", url, timeout=timeout)
    if status != OK_STATUS or not isinstance(body, dict):
        return None
    return body
