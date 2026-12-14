"""Single-GPU Basalt Chat Completions adapter."""
from __future__ import annotations

from math import ceil
from typing import Callable, Mapping, Sequence

from ...core.engine import (Capability, ChatRequest, Engine, Incompatible, LaunchPatch, LaunchSpec, Lowering,
                            Mount, Wanted, merged_mounts, merged_settings)
from ...core.primitives import (Capacity, Constraint, KVCachePrecision, LogProbs, Reasoning, ReasoningBudget,
                                Sampling, Speculation, ToolCalls, Weights)
from ...http import get_object
from ..common import (HEALTH_PATH, IDENTIFY_TIMEOUT_SECONDS, JSON_FORMAT_FIELDS, chat_body, constraint_problem,
                      fields_problem, formats_problem, logprobs_lowering, request_lowering, standard_answer,
                      tool_calls_lowering, tool_calls_problem)
from . import v0_7_3

DECLARATIONS = {v0_7_3.RELEASE: v0_7_3}
MIB_PER_GIB = 1024
NO_DRAFT = 0
NO_LOOKUP = 0
TARGET_TOKENS = 1
LOADING_STATUS = 503
PLE_STORAGE = "ram"
PORT = 8080
MODELS_MOUNT = "/models"
SERVED_MODEL_NAME = "polyagent-engine"
START_TIMEOUT_SECONDS = 600


def _weights_problem(limits, primitive: Weights) -> str | None:
    return formats_problem(limits, primitive) or (
        None if primitive.file.endswith(".basalt") else "a .basalt file is required")


def _capacity_problem(limits, primitive: Capacity) -> str | None:
    if primitive.context_tokens > limits["context_tokens"]:
        return f"context_tokens exceeds {limits['context_tokens']}"
    if primitive.parallel > limits["parallel"]:
        return f"parallel exceeds {limits['parallel']}"
    return None


def _kv_problem(limits, primitive: KVCachePrecision) -> str | None:
    if primitive.dtype not in limits["dtypes"]:
        return f"cache data type {primitive.dtype} is not declared"
    return None


def _speculation_problem(limits, primitive: Speculation) -> str | None:
    if primitive.method not in limits["methods"]:
        return f"speculative method {primitive.method} is not declared"
    if not 1 <= primitive.tokens <= limits["max_tokens"]:
        return f"expected 1 to {limits['max_tokens']} draft tokens"
    return None


def _reasoning_problem(limits, primitive: Reasoning) -> str | None:
    effort = dict(primitive.values).get("effort")
    if effort not in limits["efforts"]:
        return f"reasoning effort {effort!r} is not one of {limits['efforts']}"
    return fields_problem(limits, primitive)


LIMIT_CHECKS: Mapping[type, Callable] = {
    Weights: _weights_problem, Capacity: _capacity_problem, KVCachePrecision: _kv_problem,
    Speculation: _speculation_problem, Sampling: fields_problem, Reasoning: _reasoning_problem,
    Constraint: constraint_problem, ToolCalls: tool_calls_problem,
}


def _weights(capability: Capability, primitive: Weights) -> Lowering:
    path = f"{MODELS_MOUNT}/{primitive.folder}/{primitive.file}"
    mount = Mount("models", MODELS_MOUNT, primitive.folder)
    return Lowering(capability, LaunchPatch({"--model": path, "--alias": SERVED_MODEL_NAME}, (mount,)))


def _capacity(capability: Capability, primitive: Capacity) -> Lowering:
    settings = {"--max-context": primitive.context_tokens, "--max-running": primitive.parallel}
    return Lowering(capability, LaunchPatch(settings))


def _kv(capability: Capability, primitive: KVCachePrecision) -> Lowering:
    return Lowering(capability, LaunchPatch({"--kv": primitive.dtype}))


def _speculation(capability: Capability, primitive: Speculation) -> Lowering:
    # A verification window includes the target's token. Disable prompt lookup so it cannot extend the window.
    settings = {"--drafter": primitive.method, "--spec": primitive.tokens + TARGET_TOKENS, "--suffix-draft": NO_LOOKUP}
    return Lowering(capability, LaunchPatch(settings))


def _sampling(capability: Capability, primitive: Sampling) -> Lowering:
    return request_lowering(capability, dict(primitive.values))


def _effort(capability: Capability, primitive: Reasoning) -> Lowering:
    return request_lowering(capability, {"reasoning_effort": dict(primitive.values)["effort"]})


def _budget(capability: Capability, primitive: ReasoningBudget) -> Lowering:
    return request_lowering(capability, {"reasoning_budget_tokens": primitive.tokens})


CONSTRAINT_FIELDS = {**JSON_FORMAT_FIELDS, "grammar": lambda grammar: {"grammar": grammar}}


def _constraint(capability: Capability, primitive: Constraint) -> Lowering:
    fields = CONSTRAINT_FIELDS[primitive.kind](primitive.value)
    return Lowering(capability, LaunchPatch(capability.settings), fields, capability.guarantee)


LOWERINGS: Mapping[type, Callable] = {
    Weights: _weights, Capacity: _capacity, KVCachePrecision: _kv, Speculation: _speculation,
    Sampling: _sampling, Reasoning: _effort, ReasoningBudget: _budget,
    Constraint: _constraint, ToolCalls: tool_calls_lowering, LogProbs: logprobs_lowering,
}


def _reserve(hardware: Mapping[str, object]) -> dict[str, int]:
    """Reserve the part outside the cache budget. Request scratch can still use that space."""
    if "gpu_memory_gb" not in hardware:
        return {}
    spare = hardware["gpu_total_gb"] - hardware["gpu_memory_gb"]
    return {"--vram-reserve-mib": ceil(spare * MIB_PER_GIB)}


def _add_fields(body: dict, fields: Mapping[str, object]) -> None:
    overlap = body.keys() & fields.keys()
    if overlap:
        raise ValueError(f"repeated Basalt request fields: {sorted(overlap)}")
    body.update(fields)


class Basalt(Engine):
    name = "basalt"
    releases = tuple(DECLARATIONS)

    def capabilities(self) -> Sequence[Capability]:
        return DECLARATIONS[self.release].CAPABILITIES

    def incompatible(self) -> Sequence[Incompatible]:
        return DECLARATIONS[self.release].INCOMPATIBLE

    def limit_problem(self, capability: Capability, wanted: Wanted) -> str | None:
        check = LIMIT_CHECKS.get(type(wanted.primitive))
        return check(capability.limits, wanted.primitive) if check else None

    def lower(self, capability: Capability, wanted: Wanted) -> Lowering:
        return LOWERINGS[type(wanted.primitive)](capability, wanted.primitive)

    def launch_spec(self, model, container_name, lowerings: Sequence[Lowering],
                    hardware: Mapping[str, object]) -> LaunchSpec:
        if hardware.get("gpus") != 1:
            raise ValueError("Basalt requires hardware.gpus 1")
        settings = {"--spec": NO_DRAFT, "--ple-io": PLE_STORAGE, "--health-loading": LOADING_STATUS,
                    **_reserve(hardware), **merged_settings(lowerings)}
        flags = [text for flag, value in settings.items() for text in (flag, str(value))]
        arguments = ("--host", "0.0.0.0", "--port", str(PORT), "--allowed-host", container_name, *flags)
        return LaunchSpec(image="", arguments=arguments, environment={}, mounts=merged_mounts(lowerings),
                          port=PORT, health_path=HEALTH_PATH, start_timeout_seconds=START_TIMEOUT_SECONDS,
                          gpus=True, shm_gb=hardware.get("shm_gb"))

    def build_request(self, request: ChatRequest, lowerings: Sequence[Lowering]) -> dict:
        body = chat_body(SERVED_MODEL_NAME, request)
        for lowering in lowerings:
            _add_fields(body, lowering.request)
        return body

    def read_response(self, raw: Mapping[str, object]) -> dict:
        return standard_answer(raw)

    def identify(self, base_url: str) -> str:
        url = base_url.rstrip("/")
        health = get_object(url + HEALTH_PATH, IDENTIFY_TIMEOUT_SECONDS) or {}
        if health.get("service") != "basalt" or health.get("loaded") is not True:
            raise RuntimeError(f"{url}/health did not report a loaded Basalt model")
        props = get_object(url + "/props", IDENTIFY_TIMEOUT_SECONDS) or {}
        info = props.get("basalt")
        if not isinstance(info, dict) or not info.get("version"):
            raise RuntimeError(f"{url}/props did not report a Basalt version")
        return str(info["version"])
