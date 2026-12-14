"""SGLang adapter. Masks and biases share the one `logit_bias` field, which keeps a declared entry limit."""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

from ...core.engine import (Capability, ChatRequest, Engine, Incompatible, LaunchPatch, LaunchSpec, Lowering, Mount,
                            Wanted, merged_mounts, merged_settings)
from ...core.plan import RequestRejected, reasons_model
from ...core.primitives import (Capacity, Choices, Constraint, LogProbs, Sampling, TokenBias, TokenMask, ToolCalls,
                                Weights)
from ...http import get_object
from ..common import (HEALTH_PATH, IDENTIFY_TIMEOUT_SECONDS, JSON_FORMAT_FIELDS, chat_body, choices_lowering,
                      constraint_problem, fields_problem, formats_problem, logprobs_lowering, request_lowering,
                      standard_answer, tool_calls_lowering, tool_calls_problem)
from . import v1_0_0

DECLARATIONS = {v1_0_0.RELEASE: v1_0_0}
PORT = 30000
MODELS_MOUNT = "/models"
SERVED_MODEL_NAME = "polyagent-engine"
LAUNCH_COMMAND = ("python3", "-m", "sglang.launch_server")
FRACTION_DIGITS = 3


# Limits that depend on the primitive. Each returns why the capability cannot carry it, or None.

def _entries_problem(limits, entries: int) -> str | None:
    if entries <= limits["max_entries"]:
        return None
    return f"limit exceeded: {entries} entries, at most {limits['max_entries']}"


def _mask_problem(limits, primitive: TokenMask) -> str | None:
    return _entries_problem(limits, len(primitive.ids()))


def _bias_problem(limits, primitive: TokenBias) -> str | None:
    return _entries_problem(limits, len(primitive.bias))


def _constraint_problem(limits, primitive: Constraint) -> str | None:
    if primitive.kind in v1_0_0.NOT_DECLARED:
        return v1_0_0.NOT_DECLARED[primitive.kind]
    return constraint_problem(limits, primitive)


LIMIT_CHECKS: Mapping[type, Callable] = {
    Weights: formats_problem, TokenMask: _mask_problem, TokenBias: _bias_problem,
    Constraint: _constraint_problem, Sampling: fields_problem, ToolCalls: tool_calls_problem,
}


# Lowerings, one per primitive type.

def _lower_weights(capability: Capability, primitive: Weights) -> Lowering:
    settings = {"--model-path": f"{MODELS_MOUNT}/{primitive.folder}", "--served-model-name": SERVED_MODEL_NAME}
    return Lowering(capability, LaunchPatch(settings, (Mount("models", MODELS_MOUNT, primitive.folder),)))


def _lower_capacity(capability: Capability, primitive: Capacity) -> Lowering:
    settings = {"--context-length": primitive.context_tokens, "--max-running-requests": primitive.parallel}
    return Lowering(capability, LaunchPatch(settings))


def _lower_token_mask(capability: Capability, primitive: TokenMask) -> Lowering:
    return request_lowering(capability, {"logit_bias": {str(token): v1_0_0.MASK_BIAS for token in primitive.ids()}})


def _lower_token_bias(capability: Capability, primitive: TokenBias) -> Lowering:
    return request_lowering(capability, {"logit_bias": {str(token): value for token, value in primitive.bias}})


def _lower_constraint(capability: Capability, primitive: Constraint) -> Lowering:
    return request_lowering(capability, JSON_FORMAT_FIELDS[primitive.kind](primitive.value))


def _lower_sampling(capability: Capability, primitive: Sampling) -> Lowering:
    return request_lowering(capability, {v1_0_0.SAMPLING[name]: value for name, value in primitive.values})


LOWERINGS: Mapping[type, Callable] = {
    Weights: _lower_weights, Capacity: _lower_capacity, TokenMask: _lower_token_mask,
    TokenBias: _lower_token_bias, Constraint: _lower_constraint, Sampling: _lower_sampling,
    ToolCalls: tool_calls_lowering, LogProbs: logprobs_lowering, Choices: choices_lowering,
}


def memory_fraction(hardware: Mapping[str, object]) -> dict[str, object]:
    """A GPU budget as `--mem-fraction-static`: the budget less what the process holds outside the fraction."""
    budget, total = hardware.get("gpu_memory_gb"), hardware.get("gpu_total_gb")
    if budget is None:
        return {}
    inside = budget - v1_0_0.MEMORY_OUTSIDE_FRACTION_GB
    if inside <= 0:
        raise ValueError(f"hardware.gpu_memory_gb {budget} must exceed the {v1_0_0.MEMORY_OUTSIDE_FRACTION_GB} GB "
                         f"the engine holds outside its memory fraction")
    return {"--mem-fraction-static": round(inside / total, FRACTION_DIGITS)}


def _combined(current: float, added: float) -> float:
    """A mask entry stays a mask whatever bias meets it; biases add up."""
    if v1_0_0.MASK_BIAS in (current, added):
        return v1_0_0.MASK_BIAS
    return current + added


def merge_bias(current: Mapping[str, float], added: Mapping[str, float]) -> dict[str, float]:
    return {**current, **{token: _combined(current.get(token, 0.0), value) for token, value in added.items()}}


def _write(body: dict, name: str, value: object) -> None:
    """`logit_bias` is merged; any other field written twice is an error."""
    if name not in body:
        body[name] = value
        return
    if name != "logit_bias":
        raise ValueError(f"two lowerings write the engine field {name!r}")
    body[name] = merge_bias(body[name], value)


def _require_within_limit(body: Mapping[str, object]) -> None:
    """The merged field is checked again: the engine never sees more entries than the declared limit."""
    entries = len(body.get("logit_bias", ()))
    if entries > v1_0_0.MAX_BIAS_ENTRIES:
        reason = f"limit exceeded: logit_bias has {entries} entries, at most {v1_0_0.MAX_BIAS_ENTRIES}"
        raise RequestRejected("unrealizable", [reason], "logit_bias")


class SGLang(Engine):
    name = "sglang"
    releases = tuple(DECLARATIONS)

    def capabilities(self) -> Sequence[Capability]:
        return DECLARATIONS[self.release].CAPABILITIES

    def incompatible(self) -> Sequence[Incompatible]:
        return DECLARATIONS[self.release].INCOMPATIBLE

    def declared(self, primitive_type: type, model) -> list[Capability]:
        if primitive_type is Constraint and reasons_model(model):
            return []      # where a constraint binds for a model that reasons is not checked
        return super().declared(primitive_type, model)

    def limit_problem(self, capability: Capability, wanted: Wanted) -> str | None:
        check = LIMIT_CHECKS.get(type(wanted.primitive))
        if check is None:
            return None
        return check(capability.limits, wanted.primitive)

    def lower(self, capability: Capability, wanted: Wanted) -> Lowering:
        return LOWERINGS[type(wanted.primitive)](capability, wanted.primitive)

    def launch_spec(self, model, container_name, lowerings: Sequence[Lowering],
                    hardware: Mapping[str, object]) -> LaunchSpec:
        if not hardware.get("gpus"):
            raise ValueError(f"{self.name} {self.release} is declared for GPU launches only; set hardware.gpus")
        settings = {**merged_settings(lowerings), **memory_fraction(hardware)}
        rendered = [text for name, value in settings.items() for text in (name, str(value))]
        arguments = (*LAUNCH_COMMAND, *rendered, "--host", "0.0.0.0", "--port", str(PORT))
        return LaunchSpec(image="", arguments=arguments, environment={}, mounts=merged_mounts(lowerings),
                          port=PORT, health_path=HEALTH_PATH, gpus=True, shm_gb=hardware.get("shm_gb"))

    def build_request(self, request: ChatRequest, lowerings: Sequence[Lowering]) -> dict:
        body = chat_body(SERVED_MODEL_NAME, request)
        for name, value in [(name, value) for lowering in lowerings for name, value in lowering.request.items()]:
            _write(body, name, value)
        _require_within_limit(body)
        return body

    def read_response(self, raw: Mapping[str, object]) -> dict:
        return standard_answer(raw)

    def renders_developer(self) -> bool:
        return DECLARATIONS[self.release].RENDERS_DEVELOPER

    def identify(self, base_url: str) -> str:
        info = get_object(base_url.rstrip("/") + "/server_info", IDENTIFY_TIMEOUT_SECONDS) or {}
        if not info.get("version"):
            raise RuntimeError(f"{base_url}/server_info did not report a version")
        return str(info["version"])
