"""Declarations for vLLM `0.35.0rc1.dev499+gf07ca0633`, in `vllm/vllm-openai@sha256:7678c1f0…`.

The build's installed source is its documentation: a declaration is "doc" with the installed file path
(relative to the `vllm` package) unless a probe of `probes.py` passed on this build (2026-12-09, one RTX 5090
that two small services share; image input, `logprobs` and `n` on 2026-12-10, the card dedicated). Read from:
`engine/arg_utils.py`, `config/{cache,attention,structured_outputs,speculative,multimodal,engram}.py`,
`reasoning/__init__.py`, `parser/qwen4.py`, `model_executor/models/registry.py`,
`models/qwen4_exp/nvidia/qsa_indexer.py`, `entrypoints/openai/chat_completion/protocol.py`, `sampling_params.py`,
`v1/worker/gpu/sample/{logit_bias,sampler}.py`, `v1/worker/gpu/sample/logits_processor/`,
`utils/argparse_utils.py`, `entrypoints/serve/instrumentator/basic.py`, `_version.py`, `envs.py`.
"""
from __future__ import annotations

from typing import Sequence

from ....core.engine import Evidence, Incompatible
from ....core.primitives import Choices, Constraint, Primitive, Sampling, ToolCalls
from ...common import BEFORE_MASK
from ..declarations import ReleaseData, capabilities
from ..families import qwen4

RELEASE = "0.35.0rc1.dev499+gf07ca0633"
REPORTED_VERSION = RELEASE           # `GET /version` returns `vllm.version.__version__` (`_version.py`)


def source(path: str) -> Evidence:
    return Evidence.doc(f"installed vllm/{path}")


FAMILIES = {
    # Registry maps Qwen4MoeForConditionalGeneration to `vllm.models.qwen4_exp`; the `qwen4` reasoning parser is
    # registered; `--language-model-only` and `--attention-config` exist; the checkpoint takes images and video
    # (D27). The Qwen4 QSA indexer takes only bf16 (its "auto") or fp8 (`models/qwen4_exp/nvidia/qsa_indexer.py`);
    # a dotted flag's value is read as JSON, else as a human-readable size such as `80g`, else as text
    # (`utils/argparse_utils.py`).
    "qwen4": qwen4(),
}
# Launch flags, as in `engine/arg_utils.py`. Booleans are BooleanOptionalAction: `--flag` / `--no-flag`.
FLAGS = {
    "max_model_len": "--max-model-len", "max_num_seqs": "--max-num-seqs", "kv_cache_dtype": "--kv-cache-dtype",
    "speculative_config": "--speculative-config", "served_model_name": "--served-model-name",
    "reasoning_parser": "--reasoning-parser", "gpu_memory_utilization": "--gpu-memory-utilization",
    "limit_mm_per_prompt": "--limit-mm-per-prompt", "mm_processor_kwargs": "--mm-processor-kwargs",
}
# `config/cache.py`: with the extensible KV cache (default on CUDA) the utilization defaults to 1.0 and the cache
# takes what is left; a GPU shared with other processes needs a fixed cache and a utilization below 1.
FIXED_KV_CACHE = {"--enable-extensible-kv-cache": False}
# `envs.py`: the engine gives up after VLLM_ENGINE_READY_TIMEOUT_S (default 600 s); a first start compiles kernels.
LAUNCH_ENVIRONMENT = {"VLLM_ENGINE_READY_TIMEOUT_S": "1800"}
SAMPLING = {name: name for name in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                                    "presence_penalty", "frequency_penalty", "seed", "stop", "max_tokens")}
REASONING = {"effort": "reasoning_effort"}
# `sampling_params.py`: a non-negative whole number; after that many reasoning tokens the worker ends the reasoning
# (`v1/worker/gpu/sample/thinking_budget.py`). Accepted by this build through the chat request on 2026-12-09.
REASONING_BUDGET = "thinking_token_budget"
# The field's description; for Qwen4 the parser turns thinking off for `off` or `none` (`parser/qwen4.py`).
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
KV_CACHE_DTYPES = ("auto", "float16", "bfloat16", "fp8", "fp8_e4m3", "fp8_e5m2", "nvfp4")   # CacheDType, subset
# `config/speculative.py`; `ngram` takes `prompt_lookup_min` and `prompt_lookup_max` (each defaults to the other,
# else 5). Both methods started and served on this build.
SPECULATIVE_METHODS = ("mtp", "ngram")

# The `qwen4` tool-call parser and its launch flags (D19); `parallel_tool_calls: false` honoured, by a mechanism not
# isolated (D24).
TOOL_FLAGS = {"auto_tool_choice": "--enable-auto-tool-choice", "tool_call_parser": "--tool-call-parser"}
TOOL_LIMITS = {"tool_choice": ("auto", "none", "required", "function"), "parallel_tool_calls": (True, False),
               "strict_tool_choice": ("auto", "required", "function"),
               "strict_constraints": ("pattern", "minimum", "maximum")}
# `--logprobs-mode` defaults to `raw_logprobs`, read before any logits processor, the mask plugin included (D29).
LOGPROBS_TAKEN = BEFORE_MASK


def greedy(primitives: Sequence[Primitive]) -> bool:
    """A temperature of 0 among the request's sampling values, whoever set it."""
    return any(dict(primitive.values).get("temperature") == 0 for primitive in primitives
               if isinstance(primitive, Sampling))


# Tools with a constraint: the engine refuses neither and silently keeps one (D20). More than one choice at
# temperature 0: the engine refuses it (`SamplingParams._verify_greedy_sampling` in `sampling_params.py`; D30).
INCOMPATIBLE = (
    Incompatible(frozenset({ToolCalls, Constraint}),
                 ("tools cannot be served with a constraint such as response_format: the engine silently keeps one, "
                  "the constraint under tool_choice auto and the call under required"),
                 Evidence.probe("tools_with_response_format")),
    Incompatible(frozenset({Choices, Sampling}),
                 "n must be 1 when using greedy sampling: the engine refuses more choices at temperature 0",
                 Evidence.probe("choices_greedy"), greedy),
)

# Most entries a request field may carry (`v1/worker/gpu/sample/logit_bias.py`). The worker checks the count,
# not the frontend. On 0.1.dev26393+gf247de72b, whose `logit_bias.py` is the same file, one request with 1025
# entries stopped the engine.
REQUEST_LIMITS = {"logit_bias": 1024}
# Declarations a probe confirmed on this build.
PROBES = {"weights": "identify", "capacity": "capacity", "token_mask": "token_mask_answer",
          "response_format": "constraint_phase", "structured_outputs": "constraint_script_grammar",
          "reasoning": "reasoning_field", "reasoning_budget": "reasoning_budget", "tool_calls": "tool_calls",
          "image_input": "image_pixel_cap", "logprobs": "logprobs", "choices": "choices"}

CAPABILITIES = capabilities(ReleaseData(
    FAMILIES, source, KV_CACHE_DTYPES, SPECULATIVE_METHODS, REASONING_EFFORTS, tuple(SAMPLING), REQUEST_LIMITS,
    image_details=("auto",),   # D40: low and high did not change the image token count.
    grammar_dialects=("gbnf",), tool_limits=TOOL_LIMITS, tool_flags=TOOL_FLAGS, logprobs_taken=LOGPROBS_TAKEN,
    probes=PROBES))
