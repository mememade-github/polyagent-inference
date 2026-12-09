"""Declarations for llama.cpp b13043.

Evidence "probe" names a check in `probes.py` that passed against the image
`ghcr.io/ggml-org/llama.cpp:server-b13043`; evidence "doc" names a file at the
tag `b13043`. The facts are listed in ARCHITECTURE.md section 13.
"""
from __future__ import annotations

from ...core.engine import Capability, Evidence
from ...core.primitives import Capacity, Constraint, Sampling, TokenBias, TokenMask, Weights
from ...core.technique import Guarantee

README = "tools/server/README.md"

# Sampling field of this service -> request field of the engine.
SAMPLING = {
    "temperature": "temperature", "top_p": "top_p", "top_k": "top_k",
    "presence_penalty": "presence_penalty", "frequency_penalty": "frequency_penalty",
    "repetition_penalty": "repeat_penalty", "seed": "seed", "stop": "stop", "max_tokens": "max_tokens",
}

CAPABILITIES = (
    Capability(Weights, "--model", {"formats": ("gguf",)}, Evidence.probe("identify")),
    Capability(Capacity, "--ctx-size, --parallel", {}, Evidence.probe("capacity")),
    # The field has no phase, so the mask covers the whole output.
    Capability(TokenMask, "logit_bias", {"phases": ("all",)}, Evidence.probe("token_mask"), Guarantee.HARD),
    Capability(TokenBias, "logit_bias", {}, Evidence.doc(README), Guarantee.SOFT),
    # Phases are not checked for a model that reasons; the adapter leaves these out for one.
    Capability(Constraint, "response_format", {"kinds": ("json_schema", "json_object"), "phases": ("all",)},
               Evidence.probe("constraint_json_schema"), Guarantee.HARD),
    Capability(Constraint, "grammar", {"kinds": ("grammar",), "dialects": ("gbnf",), "phases": ("all",)},
               Evidence.probe("constraint_script_grammar"), Guarantee.HARD),
    Capability(Sampling, "request fields", {"fields": tuple(SAMPLING)}, Evidence.doc(README)),
)
