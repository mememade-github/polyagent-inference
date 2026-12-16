"""Single-card ICN server with a read-only split GGUF and an optional vision projector."""
from __future__ import annotations

import json
import time
from pathlib import PurePosixPath
from typing import Mapping, Sequence

from ...core.engine import (Capability, ChatRequest, Engine, LaunchPatch, LaunchSpec, Lowering, Mount,
                            Wanted, merged_mounts, merged_settings)
from ...core.plan import RequestRejected
from ...core.primitives import Capacity, Constraint, ImageInput, Reasoning, Sampling, ToolCalls, Weights
from ...http import destination, request_json
from ..common import (HEALTH_PATH, IDENTIFY_TIMEOUT_SECONDS, add_fields, chat_body, check_limits, constraint_problem,
                      effort_lowering, fields_problem, formats_problem, reasoning_problem, request_lowering,
                      sampling_lowering, standard_answer, tool_calls_lowering)
from ..tool_grammar import compose, selected, tool_problem
from . import v0_3_33 as release

PORT = 8080
MODELS = "/models"
DATA = "/data:uid=1000,gid=1000,mode=700"
INSTALLATION = "/opt/magnitude/inference"
START_TIMEOUT_SECONDS = 600
DISCOVERY_SECONDS = 60
# The image normally starts the web application. ICN needs a file before its first scan.
# Only positional arguments carry data. Missing credentials must never start an open server.
START = r'''
: "${MAGNITUDE_ICN_AUTH_TOKEN:?set the engine token}"
printf '%s\n' "$1" | sha256sum --strict --check -
printf '%s' "$2" > /data/local.json
shift 2
exec tini -- "$@"
'''.strip()


def _weights_problem(limits, model, primitive: Weights) -> str | None:
    """The fixed context and drafter settings address a specific ICN local model ID."""
    artifact = model.artifact(limits["checkpoint"])
    if not artifact or not artifact.companions:
        return "the pinned split GGUF is required"
    vision = model.artifact(limits["checkpoint"], images=True)
    allowed = (tuple(artifact.named_files().items()), tuple(vision.named_files().items()))
    if primitive.folder != artifact.folder() or primitive.file != artifact.file or primitive.shards not in allowed:
        return f"the local model ID requires checkpoint {artifact.id}"
    return formats_problem(limits, primitive)


def _image_problem(limits, wanted: Wanted) -> str | None:
    artifact = wanted.model.artifact(limits["checkpoint"], images=True)
    if not artifact or not artifact.projector:
        return "image input requires a pinned projector"
    if wanted.primitive.max_pixels != limits["max_pixels"]:
        return f"the processor fixes max_pixels at {limits['max_pixels']}"
    return None


def _capacity_problem(limits, primitive: Capacity) -> str | None:
    if (primitive.context_tokens, primitive.parallel) != (limits["context_tokens"], limits["parallel"]):
        return f"expected context_tokens={limits['context_tokens']}, parallel={limits['parallel']}"
    return None


def _weights(capability: Capability, primitive: Weights) -> Lowering:
    folder = PurePosixPath(primitive.folder)
    directory = str((folder / primitive.file).parent)
    manifest = "\n".join(f"{digest}  {MODELS}/{folder / name}" for name, digest in primitive.shards)
    # ICN automatically attaches a projector beside the shards. Expose only the selected files.
    mounts = tuple(Mount("models", MODELS, str(folder / name)) for name, _ in primitive.shards)
    return Lowering(capability, LaunchPatch({"root": f"{MODELS}/{directory}", "manifest": manifest}, mounts))


def _capacity(capability: Capability, primitive: Capacity) -> Lowering:
    return Lowering(capability, LaunchPatch({"context": primitive.context_tokens}))


def _constraint(capability: Capability, primitive: Constraint) -> Lowering:
    output = {"type": primitive.kind}
    if primitive.kind == "grammar":
        output["grammar"] = primitive.value
    return request_lowering(capability, {"response_format": output})


LIMIT_CHECKS = {Capacity: _capacity_problem, Sampling: fields_problem, Constraint: constraint_problem,
                Reasoning: reasoning_problem, ToolCalls: tool_problem}
LOWERINGS = {Weights: _weights, Capacity: _capacity, Sampling: sampling_lowering, Reasoning: effort_lowering,
             Constraint: _constraint, ToolCalls: tool_calls_lowering}


def _native_command(settings: dict) -> tuple[str, ...]:
    context = {"_tag": "Fixed", "tokens": settings["context"]}
    configuration = {"roots": [{"kind": "Folder", "path": settings["root"], "enabled": True}],
                     "added": [], "hidden": [],
                     "contexts": [{"modelId": release.MODEL, "context": context}],
                     "drafters": [{"modelId": release.MODEL, "drafter": {"_tag": "None"}}]}
    return ("-ec", START, "launch", settings["manifest"], json.dumps(configuration),
            f"{INSTALLATION}/bin/magnitude-inference", "serve", "--bind", f"0.0.0.0:{PORT}",
            "--installation", f"{INSTALLATION}/installation.json", "--model-store", "/data/models",
            "--cache-root", "/data/cache", "--local-models-config", "/data/local.json",
            "--model-idle-timeout-minutes", "0")


def _read(base_url: str, path: str) -> dict:
    target = destination(base_url.rstrip("/") + path, release.AUTH)
    status, reply = request_json("GET", target, timeout=IDENTIFY_TIMEOUT_SECONDS)
    if status != 200 or not isinstance(reply, dict):
        raise RuntimeError(f"Magnitude {path} returned HTTP {status} or invalid JSON")
    return reply


def _model(base_url: str) -> dict:
    """Readiness precedes the asynchronous inventory scan. Never choose an arbitrary listed model."""
    deadline = time.monotonic() + DISCOVERY_SECONDS
    models = _read(base_url, "/v1/models").get("data")
    while models == [] and time.monotonic() < deadline:
        time.sleep(1)
        models = _read(base_url, "/v1/models").get("data")
    if not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], dict):
        raise RuntimeError("expected exactly one discovered Magnitude model")
    return models[0]


class Magnitude(Engine):
    name = "magnitude"
    releases = (release.RELEASE,)
    bearer_env = release.AUTH

    def capabilities(self) -> Sequence[Capability]:
        return release.CAPABILITIES

    def incompatible(self):
        return release.INCOMPATIBLE

    def renders_developer(self) -> bool:
        return False

    def limit_problem(self, capability: Capability, wanted: Wanted) -> str | None:
        if isinstance(wanted.primitive, ImageInput):
            return _image_problem(capability.limits, wanted)
        if isinstance(wanted.primitive, Weights):
            return _weights_problem(capability.limits, wanted.model, wanted.primitive)
        return check_limits(LIMIT_CHECKS, capability, wanted.primitive)

    def lower(self, capability: Capability, wanted: Wanted) -> Lowering:
        if isinstance(wanted.primitive, ImageInput):
            # The selected weights already supply the projector. ICN discovers it without a flag.
            return Lowering(capability)
        return LOWERINGS[type(wanted.primitive)](capability, wanted.primitive)

    def launch_spec(self, model, container_name, lowerings: Sequence[Lowering],
                    hardware: Mapping[str, object]) -> LaunchSpec:
        if hardware.get("gpus") != 1 or "gpu_memory_gb" in hardware:
            raise ValueError("Magnitude requires one dedicated GPU with automatic placement")
        return LaunchSpec(image="", arguments=_native_command(merged_settings(lowerings)),
                          environment={self.bearer_env: None}, mounts=merged_mounts(lowerings),
                          port=PORT, health_path=HEALTH_PATH, start_timeout_seconds=START_TIMEOUT_SECONDS,
                          gpus=True, shm_gb=hardware.get("shm_gb"), entrypoint="/bin/sh", tmpfs=(DATA,),
                          health_command=f"curl -fsS -o /dev/null http://127.0.0.1:{PORT}{HEALTH_PATH}")

    def build_request(self, request: ChatRequest, lowerings: Sequence[Lowering]) -> dict:
        # ICN projects instructions after the leading block into user messages.
        started = False
        for message in request.messages:
            if message["role"] not in ("system", "developer"):
                started = True
            elif started:
                raise RequestRejected("unsupported_field", ["Magnitude requires leading instructions"], "messages")
        body = chat_body(release.MODEL, request)
        for lowering in lowerings:
            add_fields("Magnitude", body, lowering.request)
        if selected(lowerings):
            output = dict(body.get("response_format", {}))
            compose(body, output)
            body["response_format"] = output
        return body

    def read_response(self, raw: Mapping[str, object]) -> dict:
        return standard_answer(raw)

    def identify(self, base_url: str) -> str:
        health = _read(base_url, HEALTH_PATH)
        if health.get("ready") is not True or health.get("nativeBuild") != release.BUILD:
            raise RuntimeError("Magnitude did not confirm the authenticated native build and readiness")
        model = _model(base_url)
        if model.get("id") != release.MODEL or model.get("context_length") != release.CONTEXT:
            raise RuntimeError("Magnitude reported a different model or context")
        return release.RELEASE
