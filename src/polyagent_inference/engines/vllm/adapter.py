"""vLLM adapter. All knowledge of one release is in its declarations module; this module only applies it."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Callable, Mapping, Sequence

from ...core.engine import (Capability, ChatRequest, Engine, Incompatible, LaunchPatch, LaunchSpec, Lowering, Mount,
                            Wanted, merged_mounts, merged_settings, split_settings)
from ...core.plan import RequestRejected, reasons_model
from ...core.primitives import (Capacity, Choices, Constraint, ImageInput, KVCachePrecision, LogProbs, Phase, Reasoning,
                                ReasoningBudget, Sampling, Speculation, TokenBias, TokenMask, ToolCalls, Weights)
from ...http import get_object
from ...models.spec import IMAGE
from ..common import (HEALTH_PATH, IDENTIFY_TIMEOUT_SECONDS, JSON_FORMAT_FIELDS, chat_body, choices_lowering,
                      constraint_problem, fields_problem, formats_problem, logprobs_lowering, request_lowering,
                      standard_answer, tool_calls_lowering, tool_calls_problem)
from .families import Family
from .plugin import MASK_DIRECTORY_VARIABLE, PHASE_KEYS, plugin_mounts
from .releases import declared_releases

DECLARATIONS: dict[str, ModuleType] = declared_releases()
PORT = 8000
MODELS_MOUNT = "/models"
SERVED_MODEL_NAME = "polyagent-engine"
START_TIMEOUT_SECONDS = 1800        # a first start compiles kernels
UTILIZATION_DIGITS = 3
MODEL_ARGUMENT = "model"            # the positional argument of `vllm serve`


@dataclass(frozen=True)
class Target:
    """What a limit or a lowering may depend on besides the primitive: the release and the model's family."""

    declarations: ModuleType
    model: object
    family: Family | None

    def flag(self, name: str) -> str:
        return self.declarations.FLAGS[name]


# Limits that depend on the primitive. Each returns why the capability cannot carry it, or None.

def _weights_problem(limits, primitive: Weights, target: Target) -> str | None:
    if reasons_model(target.model) and not target.family.reasoning_parser:
        return f"family {target.model.family} has no reasoning parser declared"
    return formats_problem(limits, primitive)


def _kv_cache_problem(limits, primitive: KVCachePrecision, target: Target) -> str | None:
    if primitive.dtype in limits["dtypes"]:
        return None
    return f"cache data type {primitive.dtype} is not declared"


def _speculation_problem(limits, primitive: Speculation, target: Target) -> str | None:
    if primitive.method in limits["methods"]:
        return None
    return f"speculative method {primitive.method} is not declared"


def _bias_problem(limits, primitive: TokenBias, target: Target) -> str | None:
    entries = len(primitive.bias)
    if entries <= limits["max_entries"]:
        return None
    return f"limit exceeded: {entries} entries, at most {limits['max_entries']}"


def _mask_problem(limits, primitive: TokenMask, target: Target) -> str | None:
    folders = {str(Path(ref.path).parent) for ref in primitive.masks}
    if len(folders) <= 1:
        return None
    return "mask files come from more than one folder"


def _reasoning_problem(limits, primitive: Reasoning, target: Target) -> str | None:
    effort = dict(primitive.values).get("effort")
    if effort is not None and effort not in limits["efforts"]:
        return f"reasoning effort {effort!r} is not one of {list(limits['efforts'])}"
    return fields_problem(limits, primitive)


LIMIT_CHECKS: Mapping[type, Callable] = {
    Weights: _weights_problem, KVCachePrecision: _kv_cache_problem, Speculation: _speculation_problem,
    TokenBias: _bias_problem, TokenMask: _mask_problem, Reasoning: _reasoning_problem,
    Constraint: lambda limits, primitive, target: constraint_problem(limits, primitive),
    Sampling: lambda limits, primitive, target: fields_problem(limits, primitive),
    ToolCalls: lambda limits, primitive, target: tool_calls_problem(limits, primitive),
}


# Lowerings, one per primitive type.

def _lower_weights(capability: Capability, primitive: Weights, target: Target) -> Lowering:
    settings = {MODEL_ARGUMENT: f"{MODELS_MOUNT}/{primitive.folder}",
                target.flag("served_model_name"): SERVED_MODEL_NAME, **target.family.launch}
    if reasons_model(target.model):
        settings[target.flag("reasoning_parser")] = target.family.reasoning_parser
    return Lowering(capability, LaunchPatch(settings, (Mount("models", MODELS_MOUNT, primitive.folder),)))


def _lower_capacity(capability: Capability, primitive: Capacity, target: Target) -> Lowering:
    settings = {target.flag("max_model_len"): primitive.context_tokens, target.flag("max_num_seqs"): primitive.parallel}
    return Lowering(capability, LaunchPatch(settings))


def _lower_kv_cache(capability: Capability, primitive: KVCachePrecision, target: Target) -> Lowering:
    settings = {target.flag("kv_cache_dtype"): primitive.dtype, **target.family.kv_cache}
    return Lowering(capability, LaunchPatch(settings))


def _lower_speculation(capability: Capability, primitive: Speculation, target: Target) -> Lowering:
    lookup = {"prompt_lookup_min": primitive.lookup_min, "prompt_lookup_max": primitive.lookup_max}
    config = {"method": primitive.method, "num_speculative_tokens": primitive.tokens,
              **{name: value for name, value in lookup.items() if value is not None}}
    return Lowering(capability, LaunchPatch({target.flag("speculative_config"): json.dumps(config)}))


def _lower_token_mask(capability: Capability, primitive: TokenMask, target: Target) -> Lowering:
    """The plugin reads the masks named in `vllm_xargs` from a read-only mount of their folder."""
    folder = str(Path(primitive.masks[0].path).parent)
    launch = LaunchPatch(capability.settings, plugin_mounts(folder))
    request = {"vllm_xargs": {PHASE_KEYS[primitive.phase.value]: [ref.key for ref in primitive.masks]}}
    return Lowering(capability, launch, request, guarantee=capability.guarantee)


def _lower_token_bias(capability: Capability, primitive: TokenBias, target: Target) -> Lowering:
    return request_lowering(capability, {"logit_bias": {str(token): value for token, value in primitive.bias}})


def _lower_constraint(capability: Capability, primitive: Constraint, target: Target) -> Lowering:
    fields = CONSTRAINT_FIELDS[primitive.kind](primitive.value)
    return Lowering(capability, LaunchPatch(capability.settings), fields, guarantee=capability.guarantee)


def _lower_sampling(capability: Capability, primitive: Sampling, target: Target) -> Lowering:
    fields = {target.declarations.SAMPLING[name]: value for name, value in primitive.values}
    return request_lowering(capability, fields)


def _lower_reasoning(capability: Capability, primitive: Reasoning, target: Target) -> Lowering:
    fields = {target.declarations.REASONING[name]: value for name, value in primitive.values}
    return request_lowering(capability, fields)


def _lower_reasoning_budget(capability: Capability, primitive: ReasoningBudget, target: Target) -> Lowering:
    return request_lowering(capability, {target.declarations.REASONING_BUDGET: primitive.tokens})


def _lower_image_input(capability: Capability, primitive: ImageInput, target: Target) -> Lowering:
    """Images up to the profile's count, the family's other modalities closed, and the pixel cap of each image."""
    counts = {**dict.fromkeys(target.family.modalities, 0), IMAGE: primitive.per_prompt}
    settings = {target.flag("limit_mm_per_prompt"): json.dumps(counts),
                target.flag("mm_processor_kwargs"): json.dumps({"max_pixels": primitive.max_pixels})}
    return Lowering(capability, LaunchPatch(settings))


CONSTRAINT_FIELDS = {**JSON_FORMAT_FIELDS, "grammar": lambda grammar: {"structured_outputs": {"grammar": grammar}}}
LOWERINGS: Mapping[type, Callable] = {
    Weights: _lower_weights, Capacity: _lower_capacity, KVCachePrecision: _lower_kv_cache,
    Speculation: _lower_speculation, TokenMask: _lower_token_mask, TokenBias: _lower_token_bias,
    Constraint: _lower_constraint, Sampling: _lower_sampling, Reasoning: _lower_reasoning,
    ReasoningBudget: _lower_reasoning_budget,
    ToolCalls: lambda capability, primitive, target: tool_calls_lowering(capability, primitive),
    ImageInput: _lower_image_input,
    LogProbs: lambda capability, primitive, target: logprobs_lowering(capability, primitive),
    Choices: lambda capability, primitive, target: choices_lowering(capability, primitive),
}


# Launch arguments.

def render_setting(name: str, value: object) -> list[str]:
    """A boolean is `--flag` or `--no-flag`; None keeps the engine default; anything else is `--flag value`."""
    if value is None:
        return []
    if value is True:
        return [name]
    if value is False:
        return ["--no-" + name.removeprefix("--")]
    return [name, str(value)]


def gpu_budget(hardware: Mapping[str, object], declarations: ModuleType) -> dict[str, object]:
    """A GPU shared with other processes: fix the cache size and use only the budget (the schema checked both)."""
    budget, total = hardware.get("gpu_memory_gb"), hardware.get("gpu_total_gb")
    if budget is None:
        return {}
    utilization = round(budget / total, UTILIZATION_DIGITS)
    return {**declarations.FIXED_KV_CACHE, declarations.FLAGS["gpu_memory_utilization"]: utilization}


def text_only(family: Family, lowerings: Sequence[Lowering]) -> Mapping[str, object]:
    """The family's text-only settings, unless a lowering opens image input."""
    if any(lowering.capability.primitive is ImageInput for lowering in lowerings):
        return {}
    return family.text_only


# Request fields that several lowerings may write.

def merge_xargs(current: Mapping[str, list], added: Mapping[str, list]) -> dict[str, list]:
    """Mask lists of one phase are united."""
    keys = [*current, *(key for key in added if key not in current)]
    return {key: sorted({*current.get(key, ()), *added.get(key, ())}) for key in keys}


def merge_bias(current: Mapping[str, float], added: Mapping[str, float]) -> dict[str, float]:
    return {**current, **{token: current.get(token, 0.0) + value for token, value in added.items()}}


MERGERS = {"vllm_xargs": merge_xargs, "logit_bias": merge_bias}


class VLLM(Engine):
    name = "vllm"
    releases = tuple(DECLARATIONS)

    def __init__(self, release: str):
        super().__init__(release)
        self._declarations = DECLARATIONS[release]

    def capabilities(self) -> Sequence[Capability]:
        return self._declarations.CAPABILITIES

    def delivered_phases(self, capability: Capability, model) -> frozenset[str]:
        """For a model that never reasons, the answer phase is the whole output."""
        phases = super().delivered_phases(capability, model)
        if Phase.ANSWER.value in phases and not reasons_model(model):
            return phases | {Phase.ALL.value}
        return phases

    def incompatible(self) -> Sequence[Incompatible]:
        return self._declarations.INCOMPATIBLE

    def _target(self, model) -> Target:
        return Target(self._declarations, model, self._declarations.FAMILIES.get(model.family))

    def limit_problem(self, capability: Capability, wanted: Wanted) -> str | None:
        check = LIMIT_CHECKS.get(type(wanted.primitive))
        if check is None:
            return None
        return check(capability.limits, wanted.primitive, self._target(wanted.model))

    def lower(self, capability: Capability, wanted: Wanted) -> Lowering:
        return LOWERINGS[type(wanted.primitive)](capability, wanted.primitive, self._target(wanted.model))

    def prepare_launch_files(self, plan, store) -> None:
        if MASK_DIRECTORY_VARIABLE in plan.launch.environment and reasons_model(plan.model):
            reasoning = plan.model.reasoning
            store.markers(plan.checkpoint, reasoning.open, reasoning.close)

    def launch_spec(self, model, container_name, lowerings: Sequence[Lowering],
                    hardware: Mapping[str, object]) -> LaunchSpec:
        if not hardware.get("gpus"):
            raise ValueError(f"{self.name} {self.release} is declared for GPU launches only; set hardware.gpus")
        inputs = text_only(self._target(model).family, lowerings)
        settings = {**inputs, **merged_settings(lowerings), **gpu_budget(hardware, self._declarations)}
        arguments, environment = split_settings(settings)
        model_path = arguments.pop(MODEL_ARGUMENT)
        rendered = [text for name, value in arguments.items() for text in render_setting(name, value)]
        port = ["--host", "0.0.0.0", "--port", str(PORT)]
        return LaunchSpec(image="", arguments=(model_path, *port, *rendered),
                          environment={**self._declarations.LAUNCH_ENVIRONMENT, **environment},
                          mounts=merged_mounts(lowerings), port=PORT, health_path=HEALTH_PATH,
                          start_timeout_seconds=START_TIMEOUT_SECONDS, gpus=True, shm_gb=hardware.get("shm_gb"))

    def build_request(self, request: ChatRequest, lowerings: Sequence[Lowering]) -> dict:
        body = chat_body(SERVED_MODEL_NAME, request)
        for name, value in [(name, value) for lowering in lowerings for name, value in lowering.request.items()]:
            _write(body, name, value)
        _require_within_limits(body, self._declarations.REQUEST_LIMITS)
        return body

    def read_response(self, raw: Mapping[str, object]) -> dict:
        answer = standard_answer(raw)
        answer["choices"] = [_renamed(choice, "message") for choice in answer.get("choices", ())]
        return answer

    def read_chunk(self, raw: Mapping[str, object]) -> dict:
        chunk = dict(raw)
        chunk["choices"] = [_renamed(choice, "delta") for choice in chunk.get("choices", ())]
        return chunk

    def identify(self, base_url: str) -> str:
        version = (get_object(base_url.rstrip("/") + "/version", IDENTIFY_TIMEOUT_SECONDS) or {}).get("version")
        if not version:
            raise RuntimeError(f"{base_url}/version did not report a version")
        return release_of(str(version))


def release_of(version: str) -> str:
    """The declared release that reports `version`, or the version itself when none does."""
    named = [module.RELEASE for module in DECLARATIONS.values() if module.REPORTED_VERSION == version]
    if not named:
        return version
    return named[0]


def _require_within_limits(body: Mapping[str, object], limits: Mapping[str, int]) -> None:
    """A field merged from several lowerings is checked again: the engine must never see more than it takes."""
    over = [(name, len(body[name]), limit) for name, limit in limits.items()
            if name in body and len(body[name]) > limit]
    if over:
        name, entries, limit = over[0]
        raise RequestRejected("unrealizable", [f"limit exceeded: {name} has {entries} entries, at most {limit}"], name)


def _write(body: dict, name: str, value: object) -> None:
    """A field in MERGERS is merged; any other field written twice is an error."""
    if name not in body:
        body[name] = value
        return
    if name not in MERGERS:
        raise ValueError(f"two lowerings write the engine field {name!r}")
    body[name] = MERGERS[name](body[name], value)


def _renamed(choice: Mapping[str, object], part: str) -> dict:
    """vLLM names the reasoning part `reasoning` (V9); the gateway returns it as `reasoning_content`."""
    content = dict(choice.get(part) or {})
    if "reasoning" in content:
        content["reasoning_content"] = content.pop("reasoning")
    return {**choice, part: content}
