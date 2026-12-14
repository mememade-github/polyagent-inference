"""llama.cpp server adapter."""
from __future__ import annotations

from functools import lru_cache
from typing import Callable, Mapping, Sequence

from ...core.engine import (Capability, ChatRequest, Engine, Incompatible, LaunchPatch, LaunchSpec, Lowering, Mount,
                            Wanted, merged_mounts, merged_settings)
from ...core.plan import reasons_model
from ...core.primitives import (Capacity, Choices, Constraint, LogProbs, Sampling, TokenBias, TokenMask, ToolCalls,
                                Weights)
from ...http import get_object
from ..common import (HEALTH_PATH, IDENTIFY_TIMEOUT_SECONDS, JSON_FORMAT_FIELDS, chat_body, choices_lowering,
                      constraint_problem, fields_problem, formats_problem, logprobs_lowering, request_lowering,
                      standard_answer, tool_calls_lowering, tool_calls_problem)
from . import b13043

DECLARATIONS = {"b13043": b13043}
PORT = 8080
MODELS_MOUNT = "/models"


@lru_cache(maxsize=16)
def mask_entries(token_ids: frozenset[int]) -> tuple[tuple[int, bool], ...]:
    """`false` as a bias means the token is never produced."""
    return tuple((token, False) for token in sorted(token_ids))


class BiasTable:
    """The one `logit_bias` field that masks and biases share. A mask entry overrides a bias."""

    def __init__(self) -> None:
        self._entries: dict[int, object] = {}

    def add(self, entries) -> None:
        for token, amount in entries:
            self._entries[token] = self._combined(token, amount)

    def _combined(self, token: int, amount: object) -> object:
        current = self._entries.get(token, 0)
        if amount is False or current is False:
            return False
        return current + amount

    def as_field(self) -> list[list[object]]:
        return [[token, amount] for token, amount in self._entries.items()]


LIMIT_CHECKS: Mapping[type, Callable] = {Weights: formats_problem, Constraint: constraint_problem,
                                        Sampling: fields_problem, ToolCalls: tool_calls_problem}


# Lowerings, one per primitive type.

def _lower_weights(capability: Capability, primitive: Weights) -> Lowering:
    settings = {"--model": f"{MODELS_MOUNT}/{primitive.folder}/{primitive.file}"}
    return Lowering(capability, LaunchPatch(settings, (Mount("models", MODELS_MOUNT, primitive.folder),)))


def _lower_capacity(capability: Capability, primitive: Capacity) -> Lowering:
    # The server divides --ctx-size among its slots.
    settings = {"--ctx-size": primitive.context_tokens * primitive.parallel, "--parallel": primitive.parallel}
    return Lowering(capability, LaunchPatch(settings))


def _lower_token_mask(capability: Capability, primitive: TokenMask) -> Lowering:
    return request_lowering(capability, {"logit_bias": mask_entries(primitive.ids())})


def _lower_token_bias(capability: Capability, primitive: TokenBias) -> Lowering:
    return request_lowering(capability, {"logit_bias": primitive.bias})


def _lower_constraint(capability: Capability, primitive: Constraint) -> Lowering:
    return request_lowering(capability, CONSTRAINT_FIELDS[primitive.kind](primitive.value))


def _lower_sampling(capability: Capability, primitive: Sampling) -> Lowering:
    return request_lowering(capability, {b13043.SAMPLING[name]: value for name, value in primitive.values})


CONSTRAINT_FIELDS = {**JSON_FORMAT_FIELDS, "grammar": lambda grammar: {"grammar": grammar}}
LOWERINGS = {
    Weights: _lower_weights, Capacity: _lower_capacity, TokenMask: _lower_token_mask,
    TokenBias: _lower_token_bias, Constraint: _lower_constraint, Sampling: _lower_sampling,
    ToolCalls: tool_calls_lowering, LogProbs: logprobs_lowering, Choices: choices_lowering,
}


class LlamaCpp(Engine):
    name = "llamacpp"
    releases = tuple(DECLARATIONS)

    def __init__(self, release: str):
        super().__init__(release)
        self._declarations = DECLARATIONS[release]

    def capabilities(self) -> Sequence[Capability]:
        return self._declarations.CAPABILITIES

    def incompatible(self) -> Sequence[Incompatible]:
        return self._declarations.INCOMPATIBLE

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
        if hardware.get("gpus"):
            raise ValueError(f"a GPU launch is not declared for {self.name} {self.release}")
        arguments = ["--host", "0.0.0.0", "--port", str(PORT)]
        arguments += [text for name, value in merged_settings(lowerings).items() for text in (name, str(value))]
        arguments += self._thread_arguments(hardware)
        return LaunchSpec(image="", arguments=tuple(arguments), environment={}, mounts=merged_mounts(lowerings),
                          port=PORT, health_path=HEALTH_PATH)

    @staticmethod
    def _thread_arguments(hardware: Mapping[str, object]) -> list[str]:
        # Observed on b13043 with Qwen2.5-0.5B-Instruct Q4_K_M: with the default thread count, about 0.5 tokens/s.
        if not hardware.get("cpus"):
            return []
        return ["--threads", str(hardware["cpus"])]

    def build_request(self, request: ChatRequest, lowerings: Sequence[Lowering]) -> dict:
        body = chat_body(request.model, request)
        fields = [(name, value) for lowering in lowerings for name, value in lowering.request.items()]
        bias = BiasTable()
        for name, value in fields:
            self._write(body, bias, name, value)
        if bias.as_field():
            body["logit_bias"] = bias.as_field()
        return body

    @staticmethod
    def _write(body: dict, bias: BiasTable, name: str, value: object) -> None:
        if name == "logit_bias":
            bias.add(value)
            return
        if name in body:
            raise ValueError(f"two lowerings write the engine field {name!r}")
        body[name] = value

    def read_response(self, raw: Mapping[str, object]) -> dict:
        return standard_answer(raw)

    def identify(self, base_url: str) -> str:
        props = get_object(base_url.rstrip("/") + "/props", IDENTIFY_TIMEOUT_SECONDS) or {}
        build = props.get("build_info")
        if not build:
            raise RuntimeError(f"{base_url}/props did not report build_info")
        return str(build).split("-", 1)[0]
