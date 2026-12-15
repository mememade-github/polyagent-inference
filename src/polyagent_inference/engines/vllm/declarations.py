"""Builds a release's capability declarations from that release's data (ARCHITECTURE.md section 4.4).

A release module passes its family table, the values it accepts, where the
evidence for each declaration is, and which declarations a probe has confirmed
on it; nothing here is assumed across releases.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

from ...core.engine import Capability, Evidence
from ...core.primitives import (Capacity, Choices, Constraint, ImageInput, KVCachePrecision, LogProbs, Reasoning,
                                ReasoningBudget, Sampling, Speculation, TokenBias, TokenMask, ToolCalls, Weights)
from ...core.technique import Guarantee
from ...models.spec import IMAGE
from .families import Family
from .plugin import plugin_settings

CONSTRAINTS_IN_REASONING = "--structured-outputs-config.enable_in_reasoning"
DEFAULT_PHASE = {CONSTRAINTS_IN_REASONING: None}       # unset keeps the default, false
WHOLE_OUTPUT = {CONSTRAINTS_IN_REASONING: "true"}
JSON_KINDS = ("json_schema", "json_object")
VARIANTS = {"default": "enable_in_reasoning unset", "in_reasoning": "enable_in_reasoning=true"}


@dataclass(frozen=True)
class ReleaseData:
    """What one release accepts, and where the evidence for it is."""

    families: Mapping[str, Family]
    source: Callable[[str], Evidence]           # evidence for a file of the release, relative to the `vllm` package
    kv_cache_dtypes: tuple[str, ...]
    speculative_methods: tuple[str, ...]
    reasoning_efforts: tuple[str, ...]
    sampling_fields: tuple[str, ...]
    request_limits: Mapping[str, int]           # engine request field -> most entries the engine takes
    logprobs_taken: str                         # where the returned log-probabilities are read, relative to a mask
    image_details: tuple[str, ...] = ()
    grammar_dialects: tuple[str, ...] = ()      # dialects `structured_outputs.grammar` is known to accept
    tool_limits: Mapping[str, object] = field(default_factory=dict)   # tool choices and parallel-call values honoured
    tool_flags: Mapping[str, str] = field(default_factory=dict)       # "auto_tool_choice", "tool_call_parser" flags
    probes: Mapping[str, str] = field(default_factory=dict)    # declaration key -> probe that passed on the release

    def evidence(self, key: str, path: str) -> Evidence:
        """The probe that confirmed a declaration, or else the source it was read from."""
        if key in self.probes:
            return Evidence.probe(self.probes[key])
        return self.source(path)


def _constraints(via: str, kinds: tuple[str, ...], data: ReleaseData) -> tuple[Capability, ...]:
    """Where a constraint binds follows one launch option (V10): unset, the answer; true, the whole output."""
    families = frozenset(data.families)
    limits = {"kinds": kinds, "dialects": data.grammar_dialects}
    by_default = Capability(Constraint, via, {**limits, "phases": ("answer",)},
                            data.evidence(via, "config/structured_outputs.py"), Guarantee.HARD, families,
                            DEFAULT_PHASE, VARIANTS["default"])
    in_reasoning = Capability(Constraint, via, {**limits, "phases": ("all",)},
                              data.source("config/structured_outputs.py"), Guarantee.HARD, families,
                              WHOLE_OUTPUT, VARIANTS["in_reasoning"])
    return (by_default, in_reasoning)


def _tool_calls(data: ReleaseData) -> tuple[Capability, ...]:
    """One declaration per family with a tool-call parser, since each launches with its own parser name. The release's
    tool flags and limits are read only then."""
    return tuple(_tool_call_declaration(data, name, family.tool_call_parser)
                 for name, family in data.families.items() if family.tool_call_parser)


def _tool_call_declaration(data: ReleaseData, family: str, parser: str) -> Capability:
    parser_flag = data.tool_flags["tool_call_parser"]
    settings = {data.tool_flags["auto_tool_choice"]: True, parser_flag: parser}
    return Capability(ToolCalls, via=parser_flag, limits=data.tool_limits,
                      evidence=data.evidence("tool_calls", "tool_parsers/__init__.py"),
                      families=frozenset({family}), settings=settings, variant=family)


def _image_input(data: ReleaseData) -> tuple[Capability, ...]:
    """Declared for the families whose checkpoints take images, through the two launch options that bound them."""
    families = frozenset(name for name, family in data.families.items() if IMAGE in family.modalities)
    if not families:
        return ()
    evidence = data.evidence("image_input", "config/multimodal.py")
    return (Capability(ImageInput, "--limit-mm-per-prompt, --mm-processor-kwargs",
                       {"detail": data.image_details}, evidence, families=families),)


def capabilities(data: ReleaseData) -> tuple[Capability, ...]:
    source, families = data.source, data.families
    declared = frozenset(families)
    reasoning = frozenset(name for name, family in families.items() if family.reasoning_parser)
    grammar = ("grammar",) if data.grammar_dialects else ()
    return (
        Capability(Weights, "model argument", {"formats": ("safetensors",)},
                   data.evidence("weights", "engine/arg_utils.py"), None, declared),
        Capability(Capacity, "--max-model-len, --max-num-seqs", {}, data.evidence("capacity", "engine/arg_utils.py")),
        Capability(KVCachePrecision, "--kv-cache-dtype", {"dtypes": data.kv_cache_dtypes}, source("config/cache.py"),
                   None, declared),
        Capability(Speculation, "--speculative-config", {"methods": data.speculative_methods},
                   source("config/speculative.py")),
        Capability(TokenBias, "logit_bias", {"max_entries": data.request_limits["logit_bias"]},
                   source("v1/worker/gpu/sample/logit_bias.py"), Guarantee.SOFT),
        Capability(TokenMask, "plugin:token_mask", {"phases": ("all", "answer")},
                   data.evidence("token_mask", "v1/worker/gpu/sample/logits_processor/interface.py"), Guarantee.HARD,
                   None, plugin_settings("--logits-processors")),
        *_constraints("response_format", JSON_KINDS, data),
        *_constraints("structured_outputs", grammar, data),
        Capability(Sampling, "request fields", {"fields": data.sampling_fields},
                   source("entrypoints/openai/chat_completion/protocol.py")),
        Capability(Reasoning, "reasoning_effort",
                   {"fields": ("effort",), "efforts": data.reasoning_efforts},
                   data.evidence("reasoning", "entrypoints/openai/chat_completion/protocol.py"), None, reasoning),
        Capability(ReasoningBudget, "thinking_token_budget", {},
                   data.evidence("reasoning_budget", "sampling_params.py"), None, reasoning),
        *_tool_calls(data),
        *_image_input(data),
        Capability(LogProbs, "logprobs", {"taken": data.logprobs_taken},
                   data.evidence("logprobs", "entrypoints/openai/chat_completion/protocol.py")),
        Capability(Choices, "n", {}, data.evidence("choices", "entrypoints/openai/chat_completion/protocol.py")),
    )
