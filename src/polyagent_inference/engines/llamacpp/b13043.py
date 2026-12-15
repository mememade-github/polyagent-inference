"""Declarations for llama.cpp b13043.

Evidence "probe" names a check in `probes.py` that passed against the image
`ghcr.io/ggml-org/llama.cpp:server-b13043`; evidence "doc" names a file at the
tag `b13043`. The facts are listed in ARCHITECTURE.md section 13.
"""
from __future__ import annotations

from ...core.engine import Capability, Evidence, Incompatible, OutputCoverage
from ...core.primitives import (Capacity, Choices, Constraint, LogProbs, Sampling, TokenBias, TokenMask, ToolCalls,
                                Weights)
from ...core.technique import Guarantee
from ..common import BEFORE_MASK

README = "tools/server/README.md"

# Sampling field of this service -> request field of the engine.
SAMPLING = {
    "temperature": "temperature", "top_p": "top_p", "top_k": "top_k",
    "presence_penalty": "presence_penalty", "frequency_penalty": "frequency_penalty",
    "repetition_penalty": "repeat_penalty", "seed": "seed", "stop": "stop", "max_tokens": "max_tokens",
}

# Tool calls need no launch setting: the chat template is applied by default (L12). `required`, a named function and
# `parallel_tool_calls: false` are not honoured (L13), so only `auto` (and `none`, which the gateway does not send) is
# declared.
TOOL_LIMITS = {"tool_choice": ("auto", "none"), "parallel_tool_calls": (True,),
               "strict_tool_choice": ()}

CAPABILITIES = (
    Capability(Weights, "--model", {"formats": ("gguf",)}, Evidence.probe("identify")),
    Capability(Capacity, "--ctx-size, --parallel", {}, Evidence.probe("capacity")),
    # The field has no phase, so the mask covers the whole output.
    Capability(TokenMask, "logit_bias", {"phases": ("all",)}, Evidence.probe("token_mask"), Guarantee.HARD,
               coverage=OutputCoverage.TOKENS),
    Capability(TokenBias, "logit_bias", {}, Evidence.doc(README), Guarantee.SOFT),
    # Phases are not checked for a model that reasons; the adapter leaves these out for one.
    Capability(Constraint, "response_format", {"kinds": ("json_schema", "json_object"), "phases": ("all",)},
               Evidence.probe("constraint_json_schema"), Guarantee.HARD),
    Capability(Constraint, "grammar", {"kinds": ("grammar",), "dialects": ("gbnf",), "phases": ("all",)},
               Evidence.probe("constraint_script_grammar"), Guarantee.HARD, coverage=OutputCoverage.CHARACTERS),
    Capability(Sampling, "request fields", {"fields": tuple(SAMPLING)}, Evidence.doc(README)),
    Capability(ToolCalls, "chat template", TOOL_LIMITS, Evidence.probe("tool_calls"),
               families=frozenset({"qwen2"})),
    # A token masked through `logit_bias` still appears among the alternatives (L16).
    Capability(LogProbs, "logprobs", {"taken": BEFORE_MASK}, Evidence.probe("logprobs")),
    # The server refuses more choices than its slots (`--parallel`, L17); the profile's `parallel` bounds them.
    Capability(Choices, "n", {}, Evidence.probe("choices")),
)
# The server refuses tools with `response_format` or `grammar` (L14).
INCOMPATIBLE = (
    Incompatible(frozenset({ToolCalls, Constraint}),
                 "tools cannot be served with a constraint such as response_format: the engine refuses the pair",
                 Evidence.probe("tools_with_response_format")),
)
