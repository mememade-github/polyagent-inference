"""Declarations for SGLang v1.0.0, image `lmsysorg/sglang:v1.0.0@sha256:02dea624…`.

Evidence "probe" names a check in `probes.py`; evidence "doc" names a file at the tag `v1.0.0`. The facts are
rows S1 to S9 of ARCHITECTURE.md section 13. Observed on 2026-12-09 with Qwen2.5-0.5B-Instruct (safetensors) on
one RTX 5090: the launch flags below, `version` in `GET /server_info`, `response_format` with a JSON schema,
`logit_bias` (a token at -100 was not produced; up to 100,000 entries at -1e30 were accepted) and every sampling
field below but `stop`, which rests on S9.
"""
from __future__ import annotations

from ...core.engine import Capability, Evidence, Incompatible
from ...core.primitives import (Capacity, Choices, Constraint, LogProbs, Sampling, TokenBias, TokenMask, ToolCalls,
                                Weights)
from ...core.technique import Guarantee
from ..common import AFTER_MASK

RELEASE = "1.0.0"
PROTOCOL = "python/sglang/srt/entrypoints/openai/protocol.py"
SAMPLING_PARAMS = "python/sglang/srt/sampling/sampling_params.py"

# Sampling field of this service -> request field of the engine (S9).
SAMPLING = {name: name for name in ("temperature", "top_p", "top_k", "repetition_penalty",
                                    "presence_penalty", "frequency_penalty", "seed", "stop", "max_tokens")}
# The validation sets no entry limit (S2), so the adapter keeps one: the largest map observed accepted and binding
# (5,000, 28,227, 30,000 and 100,000 entries at MASK_BIAS each got HTTP 200; the engine stayed up).
MAX_BIAS_ENTRIES = 100000
# The largest magnitude the validation accepts (S2). Added to a logit it leaves the token no probability.
MASK_BIAS = -1e30
# Why a mechanism is not declared, where an operator would otherwise expect one.
NOT_DECLARED = {
    "grammar": ("no grammar dialect is declared: the default backend, XGrammar, accepted the script grammar but "
                "clamped its non-ASCII negated class to ASCII, so it did not bind (observed on 1.0.0)"),
}
BIAS_LIMITS = {"max_entries": MAX_BIAS_ENTRIES}
# GPU memory the process holds outside `--mem-fraction-static`, which sizes only the weights and the KV pool, in GB
# on the profile's scale, where the card (32,607 MiB) is 31.8. Observed: 11,340 MiB at fraction 0.3 (1,558 MiB
# outside), 9,878 MiB at 0.252 (1,661 MiB) and, at 0.198, a peak of 8,166 MiB under load (about 1,710 MiB): 26 MiB
# below the 8.0 budget (8,192 MiB).
MEMORY_OUTSIDE_FRACTION_GB = 1.7

# A `developer` message is dropped from the prompt of the Qwen2.5 model, not rendered like a system one (S20).
RENDERS_DEVELOPER = False

# The `qwen` tool-call parser (S10); `parallel_tool_calls: false` is ignored with it (S11).
TOOL_PARSER = {"--tool-call-parser": "qwen"}
TOOL_LIMITS = {"tool_choice": ("auto", "none", "required", "function"), "parallel_tool_calls": (True,),
               "strict_tool_choice": ("auto", "required", "function")}

CAPABILITIES = (
    # Launched and probed with a Qwen2 checkpoint only.
    Capability(Weights, "--model-path", {"formats": ("safetensors",)}, Evidence.probe("identify"),
               families=frozenset({"qwen2"})),
    Capability(Capacity, "--context-length, --max-running-requests", {}, Evidence.probe("capacity")),
    # The field has no phase, so the mask covers the whole output.
    Capability(TokenMask, "logit_bias", {**BIAS_LIMITS, "phases": ("all",)}, Evidence.probe("token_mask"),
               Guarantee.HARD),
    Capability(TokenBias, "logit_bias", BIAS_LIMITS, Evidence.doc(SAMPLING_PARAMS), Guarantee.SOFT),
    # Phases are not checked for a model that reasons; the adapter leaves this out for one.
    Capability(Constraint, "response_format", {"kinds": ("json_schema",), "phases": ("all",)},
               Evidence.probe("constraint_json_schema"), Guarantee.HARD),
    Capability(Sampling, "request fields", {"fields": tuple(SAMPLING)}, Evidence.doc(PROTOCOL)),
    Capability(ToolCalls, "--tool-call-parser", TOOL_LIMITS, Evidence.probe("tool_calls"),
               families=frozenset({"qwen2"}), settings=TOOL_PARSER),
    # A token masked through `logit_bias` does not appear among the alternatives (S15).
    Capability(LogProbs, "logprobs", {"taken": AFTER_MASK}, Evidence.probe("logprobs")),
    Capability(Choices, "n", {}, Evidence.probe("choices")),
)
# Tools with a constraint (S12).
INCOMPATIBLE = (
    Incompatible(frozenset({ToolCalls, Constraint}),
                 ("tools cannot be served with a constraint such as response_format: the engine answers tool_choice "
                  "auto with the constraint and no call, and refuses required or a named function"),
                 Evidence.probe("tools_with_response_format")),
)
