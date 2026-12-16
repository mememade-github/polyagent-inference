"""Magnitude profile, credential boundary and native server selection."""
import json
import secrets
import threading
import urllib.error
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from polyagent_inference import cli
from polyagent_inference.api.chat import ChatService
from polyagent_inference.core.plan import Rejected, RequestRejected
from polyagent_inference.engines.magnitude import v0_3_33 as release
from polyagent_inference.engines.probe import SCHEMA_FORMAT
from polyagent_inference.engines.tool_probes import WEATHER
from polyagent_inference.http import destination, open_stream, request_json
from polyagent_inference.launch import docker
from polyagent_inference.profiles.schema import load_profile

PROFILE = "qwen4-rtx5090-magnitude-chat"
BODY = {"model": PROFILE, "messages": [{"role": "user", "content": "안녕하세요"}]}
WITHOUT_GUARD = {"polyagent": {"techniques": {"script_guard": False}}}


@pytest.fixture
def setup(tmp_path):
    return cli.load_setup(cli.parser().parse_args(["--home", str(tmp_path), "plan", PROFILE]))


@pytest.fixture
def endpoint(monkeypatch):
    """A real HTTP origin that also tries to move the client to another path."""
    token = secrets.token_urlsafe()
    monkeypatch.setenv(release.AUTH, token)
    requests = []
    routes = {"/health": {"ready": True, "nativeBuild": release.BUILD},
              "/v1/models": {"data": [{"id": release.MODEL, "context_length": release.CONTEXT}]}}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            requests.append((self.path, self.headers.get("Authorization") == f"Bearer {token}"))
            self.send_response(302 if self.path == "/move" else 200)
            self.send_header("Location", "/unexpected")
            self.end_headers()
            self.wfile.write(json.dumps(routes.get(self.path, {})).encode())

        do_POST = do_GET

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}", requests, routes
        server.shutdown()


def test_native_identity_needs_the_configured_build_and_exact_model(setup, endpoint):
    url, requests, routes = endpoint
    assert setup.engine.identify(url) == release.RELEASE
    assert requests == [("/health", True), ("/v1/models", True)]
    routes["/v1/models"]["data"][0]["id"] = "near-match"
    with pytest.raises(RuntimeError, match="different model"):
        setup.engine.identify(url)
    routes["/health"]["nativeBuild"] = "another build"
    with pytest.raises(RuntimeError, match="native build"):
        setup.engine.identify(url)


def test_authentication_stops_at_redirects_for_json_and_streams(endpoint):
    url, requests, _ = endpoint
    moved = destination(url + "/move", release.AUTH)
    assert request_json("GET", moved)[0] == 302
    with pytest.raises(urllib.error.HTTPError) as failure:
        open_stream(moved, {})
    assert failure.value.code == 302
    request_json("POST", url + "/gateway", BODY)
    with open_stream(destination(url + "/engine", release.AUTH), BODY) as response:
        assert response.status == 200
    assert requests == [("/move", True), ("/move", True), ("/gateway", False), ("/engine", True)]


def test_plans_and_docker_commands_never_embed_the_token(setup, monkeypatch):
    token = secrets.token_urlsafe()
    monkeypatch.setenv(release.AUTH, token)
    placement = docker.Placement("weights", "internal")
    spec = setup.plan().launch
    rendered = docker.render_compose(spec, placement)
    command = docker.create_arguments(spec, placement)
    assert token not in rendered and token not in str(command)
    assert release.AUTH in command and json.loads(rendered)["services"]["engine"]["environment"] == {release.AUTH: None}
    monkeypatch.delenv(release.AUTH)
    with pytest.raises(ValueError, match=release.AUTH):
        docker.create(spec, placement)


def test_profile_rejects_unapplied_context_and_memory_settings(setup):
    profile = setup.profile
    with pytest.raises(Rejected, match="context_tokens"):
        replace(setup, profile=replace(profile, serving={**profile.serving, "context_tokens": 8192})).plan()
    hardware = {**profile.hardware, "gpu_memory_gb": 12, "gpu_total_gb": 32}
    with pytest.raises(Rejected, match="automatic placement"):
        replace(setup, profile=replace(profile, hardware=hardware)).plan()


def test_another_split_gguf_cannot_use_the_fixed_local_model_id(setup):
    other = replace(setup.checkpoint(), id="another", repo="other/Another-GGUF")
    model = replace(setup.model, artifacts=(*setup.model.artifacts, other))
    with pytest.raises(Rejected, match="requires checkpoint magnitude-nvfp4"):
        replace(setup, model=model, profile=replace(setup.profile, checkpoint=other.id)).plan()


def vision_setup(setup):
    return replace(setup, profile=load_profile("qwen4-rtx5090-magnitude-vision-chat"))


def test_vision_checks_the_projector_digest_at_start(setup):
    vision = vision_setup(setup)
    path = "NVFP4/mmproj-BF16.gguf"
    digest = vision.checkpoint().named_files()[path]
    assert f"{digest}  /models/{vision.checkpoint().folder()}/{path}" in vision.plan().launch.arguments[3]


def test_text_volume_marker_cannot_satisfy_vision(setup):
    assert docker.checkpoint_marker(setup.checkpoint()) != docker.checkpoint_marker(vision_setup(setup).checkpoint())


@pytest.mark.parametrize("images", [False, True])
def test_discovery_sees_only_selected_files(setup, images):
    selected = vision_setup(setup) if images else setup
    artifact = selected.checkpoint()
    assert [mount.folder for mount in selected.plan().launch.mounts] == [
        f"{artifact.folder()}/{name}" for name in artifact.named_files()
    ]


def test_cached_projector_cannot_be_mounted_for_text(setup):
    mounts = setup.plan().launch.mounts
    assert [mount.folder for mount in mounts] == [
        f"Qwen4-35B-A3B-GGUF/NVFP4/Qwen4-35B-A3B-NVFP4-0000{index}-of-00002.gguf" for index in (1, 2)
    ]


def test_vision_needs_the_projector_pin(setup):
    without = replace(setup.model, artifacts=(setup.checkpoint(),))
    with pytest.raises(Rejected, match="projector"):
        vision_setup(replace(setup, model=without)).plan()


def test_vision_cannot_change_the_processor_cap(setup):
    profile = vision_setup(setup).profile
    images = {**profile.serving["images"], "max_pixels": 16777216}
    with pytest.raises(Rejected, match="max_pixels"):
        replace(setup, profile=replace(profile, serving={**profile.serving, "images": images})).plan()


def test_only_a_single_choice_and_supported_request_controls_reach_icn(setup):
    service = ChatService(setup.plan(), setup.engine, "http://engine")
    request = service._prepare({**BODY, **WITHOUT_GUARD, "reasoning_effort": "high", "temperature": 0}).engine_body
    assert (request["model"], request["reasoning_effort"], request["temperature"]) == (release.MODEL, "high", 0)
    for fields in ({"n": 2}, {"logit_bias": {"20": 1}}, {"reasoning_effort": "invalid"}):
        with pytest.raises(RequestRejected):
            service._prepare({**BODY, **fields})


def test_guard_is_never_silently_removed_and_off_does_not_upgrade_schema_support(setup):
    service = ChatService(setup.plan(), setup.engine, "http://engine")
    inactive = service._prepare({**BODY, "tools": [WEATHER], "tool_choice": "none"}).engine_body
    assert "tools" not in inactive and inactive["response_format"]["type"] == "grammar"
    tool = {"tools": [WEATHER], "parallel_tool_calls": False}
    output = {"response_format": {"type": "json_object"}}
    for fields in (tool, output, {"reasoning_effort": "high"}):
        with pytest.raises(RequestRejected):
            service._prepare({**BODY, **fields})
        sent = service._prepare({**BODY, **WITHOUT_GUARD, **fields}).engine_body
        assert fields.items() <= sent.items()
    strict = {**WEATHER, "function": {**WEATHER["function"], "strict": True}}
    for fields in ({"tools": [strict]}, {"response_format": SCHEMA_FORMAT}, {**tool, **output}):
        with pytest.raises(RequestRejected):
            service._prepare({**BODY, **WITHOUT_GUARD, **fields})


@pytest.mark.parametrize("role", ["system", "developer"])
def test_instructions_never_become_user_text(setup, role):
    service = ChatService(setup.plan(), setup.engine, "http://engine")
    instruction = {"role": role, "content": "Answer in Korean."}
    leading = service._prepare({**BODY, "messages": [instruction, *BODY["messages"]]})
    assert leading.engine_body["messages"][0]["role"] == "system"
    assert bool(leading.caller_notes) == (role == "developer")
    with pytest.raises(RequestRejected, match="leading instructions"):
        service._prepare({**BODY, "messages": [*BODY["messages"], instruction]})
