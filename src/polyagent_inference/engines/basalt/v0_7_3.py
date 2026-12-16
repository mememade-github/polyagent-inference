"""Qwen4 declarations for Basalt v0.7.3. Source paths refer to the release tag."""
from ...core.engine import Capability, Evidence, Incompatible
from ...core.primitives import (Capacity, Constraint, ImageInput, KVCachePrecision, LogProbs, Reasoning, ReasoningBudget,
                                SAMPLING_FIELDS, Sampling, Speculation, ToolCalls, Weights)
from ...core.technique import Guarantee
from ..tool_grammar import SERIAL, native_conflict
from ..common import BEFORE_MASK

RELEASE = "0.7.3"
QWEN4 = Evidence.doc("docs/models/qwen4-35b-a3b.md")
SAMPLING = Evidence.doc("docs/configuration/sampling.md")
TOOLS = {"tool_choice": ("auto", "none", "required", "function"), "parallel_tool_calls": (True,),
         "strict_tool_choice": ("auto", "required", "function"), "strict_constraints": ("minimum", "maximum")}
REASONING = {"fields": ("effort",), "efforts": ("none", "low", "medium", "high", "xhigh", "max")}
JSON_FORMATS = {"kinds": ("json_schema", "json_object"), "phases": ("answer",)}

CAPABILITIES = (
    Capability(Weights, "--model", {"formats": ("basalt",)}, Evidence.probe("identify"), families=frozenset({"qwen4"})),
    Capability(Capacity, "--max-context, --max-running", {"context_tokens": 1048576, "parallel": 64},
               Evidence.probe("capacity")),
    Capability(ImageInput, "--vision", {"model": "qwen4-35b-a3b", "max_pixels": 16777216},
               Evidence.probe("image_pixel_cap"), families=frozenset({"qwen4"}), settings={"--vision": "dynamic"}),
    Capability(KVCachePrecision, "--kv", {"dtypes": ("fp16", "int8", "nvfp4")}, QWEN4),
    Capability(Speculation, "--drafter, --spec", {"methods": ("mtp", "dflash2"), "max_tokens": 7},
               Evidence.doc("src/models/qwen4exp/cli/options.cpp")),
    Capability(Sampling, "request fields", {"fields": SAMPLING_FIELDS}, SAMPLING),
    Capability(Reasoning, "reasoning_effort", REASONING, Evidence.doc("serve/models/qwen4.py")),
    Capability(ReasoningBudget, "reasoning_budget_tokens", {}, Evidence.probe("reasoning_budget")),
    Capability(LogProbs, "logprobs", {"taken": BEFORE_MASK}, Evidence.probe("logprobs")),
    Capability(Constraint, "response_format", JSON_FORMATS, Evidence.probe("constraint_json_schema"), Guarantee.HARD),
    Capability(Constraint, "grammar", {"kinds": ("grammar",), "dialects": ("gbnf",), "phases": ("answer",)},
               Evidence.probe("constraint_script_grammar"), Guarantee.HARD, settings={"--gbnf-grammar": "on"}),
    Capability(ToolCalls, "tools", TOOLS, Evidence.probe("tool_calls")), SERIAL,
)


def _uses_grammar(primitives) -> bool:
    return native_conflict(primitives) and any(
        isinstance(item, Constraint) and item.kind == "grammar" for item in primitives)


INCOMPATIBLE = (
    Incompatible(frozenset({ToolCalls, Constraint}),
                 "native tools and a GBNF grammar cannot be combined", Evidence.doc("serve/handler.py"), _uses_grammar),
)
