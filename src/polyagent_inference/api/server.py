"""The gateway's HTTP surface: inference and read-only introspection (ARCHITECTURE.md section 11)."""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar, Iterable, Mapping

from .chat import COMPLETIONS_PATH, ChatService, Reply, error_reply
from ..http import OK_STATUS, parse_json
from .describe import describe

MAX_BODY_BYTES = 8 << 20
# Connections waiting to be accepted. With the default backlog of 5, a connection was reset when 32 clients
# connected at once. 128 is four times the largest `parallel` a bundled profile declares.
LISTEN_BACKLOG = 128
NOT_FOUND = error_reply(404, "not_found", ["no such endpoint"])
NO_SUCH_MODEL = error_reply(404, "model_not_found", ["no profile is served under that model name"], "model")
MODEL_REQUIRED = error_reply(400, "invalid_request", ["model: must be a non-empty string"], "model")
PLAN_PATH = "/polyagent/plan"
MODELS_PATH = "/v1/models"
OWNER = "polyagent-inference"
INVALID_JSON = error_reply(400, "invalid_json", ["the body is not valid JSON"])
NOT_AN_OBJECT = error_reply(400, "invalid_request", ["the body must be a JSON object"])
BAD_LENGTH = error_reply(400, "invalid_request", ["Content-Length must be a whole number, 0 or more"])
TOO_LARGE = error_reply(413, "request_too_large", [f"the body exceeds {MAX_BODY_BYTES} bytes"])


class Gateway:
    """The read-only answers and the routing of a request to the profile its `model` names."""

    def __init__(self, services: Mapping[str, ChatService]):
        self._services = services
        self._created = int(time.time())       # the models' `created`: when this gateway began to serve them
        self._pages = {"/health": self._health, MODELS_PATH: self._models, PLAN_PATH: self._plans}

    def get(self, path: str) -> Reply:
        if path.startswith(MODELS_PATH + "/"):
            return self._model(urllib.parse.unquote(path[len(MODELS_PATH) + 1:]))
        page = self._pages.get(path)
        return page() if page else NOT_FOUND

    def post(self, path: str, raw: bytes) -> Reply:
        if path not in (COMPLETIONS_PATH, PLAN_PATH):
            return NOT_FOUND
        try:
            body = parse_json(raw.decode("utf-8"))
        except ValueError:
            return INVALID_JSON
        if not isinstance(body, dict):
            return NOT_AN_OBJECT
        model = body.get("model")
        if not isinstance(model, str) or not model:
            return MODEL_REQUIRED
        service = self._services.get(model)
        if service is None:
            return NO_SUCH_MODEL
        if path == PLAN_PATH:
            return service.preview(body)
        return service.stream(body) if body.get("stream") is True else service.complete(body)

    def _health(self) -> Reply:
        return Reply(OK_STATUS, {}, {"status": "ok"})

    def _models(self) -> Reply:
        return Reply(OK_STATUS, {}, {"object": "list", "data": [self._entry(name) for name in self._services]})

    def _model(self, name: str) -> Reply:
        if name not in self._services:
            return NO_SUCH_MODEL
        return Reply(OK_STATUS, {}, self._entry(name))

    def _entry(self, name: str) -> dict:
        return {"id": name, "object": "model", "created": self._created, "owned_by": OWNER}

    def _plans(self) -> Reply:
        plans = {name: describe(service.plan, service.engine) for name, service in self._services.items()}
        return Reply(OK_STATUS, {}, plans)


def body_length(header: str | None) -> int | None:
    """The declared body length; 0 when absent; None when it is not a whole number, 0 or more."""
    text = (header or "0").strip()
    if not text.isdecimal():
        return None
    return int(text)


class GatewayHandler(BaseHTTPRequestHandler):
    """HTTP for one `Gateway`; `make_server` binds the gateway."""

    protocol_version = "HTTP/1.1"
    gateway: ClassVar[Gateway]

    def log_message(self, *args) -> None:
        """Request paths and bodies are not logged."""

    def do_GET(self) -> None:
        self._send(self.gateway.get(self.path))

    def do_POST(self) -> None:
        length = body_length(self.headers.get("Content-Length"))
        if length is None:
            self._send(BAD_LENGTH)
            return
        if length > MAX_BODY_BYTES:
            self._send(TOO_LARGE)
            return
        self._send(self.gateway.post(self.path, self.rfile.read(length)))

    def _send(self, reply: Reply) -> None:
        if isinstance(reply.body, (dict, list)):
            self._send_json(reply)
            return
        self._send_events(reply)

    def _send_json(self, reply: Reply) -> None:
        data = json.dumps(reply.body, ensure_ascii=False).encode("utf-8")
        self._start(reply, {"Content-Type": "application/json; charset=utf-8", "Content-Length": str(len(data))})
        self.wfile.write(data)

    def _send_events(self, reply: Reply) -> None:
        """The events are closed however sending ends, so a caller who goes away releases what they hold."""
        self.close_connection = True
        with closing(reply.body):
            self._start(reply, {"Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache",
                                "Connection": "close"})
            self._write_events(reply.body)

    def _write_events(self, events: Iterable[bytes]) -> None:
        for event in events:
            try:
                self.wfile.write(event)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                # Closing the event iterator releases the upstream stream and any admission slot.
                print("client disconnected during a stream", file=sys.stderr)
                return

    def _start(self, reply: Reply, headers: Mapping[str, str]) -> None:
        self.send_response(reply.status)
        for name, value in {**headers, **reply.headers}.items():
            self.send_header(name, value)
        self.end_headers()


class GatewayServer(ThreadingHTTPServer):
    request_queue_size = LISTEN_BACKLOG


def make_server(services: Mapping[str, ChatService], host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    handler = type("BoundGatewayHandler", (GatewayHandler,), {"gateway": Gateway(services)})
    return GatewayServer((host, port), handler)
