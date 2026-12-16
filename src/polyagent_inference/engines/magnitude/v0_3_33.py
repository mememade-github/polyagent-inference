"""Native server in the 0.3.33 image. Source paths are relative to the CLI release tag."""
from ...core.engine import Capability, Evidence, Incompatible
from ...core.primitives import (Capacity, Constraint, ImageInput, Reasoning, REASONING_OFF, SAMPLING_FIELDS,
                                Sampling, ToolCalls, Weights)
from ...core.technique import Guarantee
from ..tool_grammar import SERIAL, native_conflict

RELEASE = "0.3.33"
BUILD = "0.1.0+src.b3115d1b4c6010ab18325bbb"
MODEL = "local:qwen4-35b-a3b-nvfp4:fd999b59d985"
CONTEXT = 32768
PARALLEL = 1
AUTH = "MAGNITUDE_ICN_AUTH_TOKEN"
CHAT = Evidence.doc("inference/engine/serving/src/chat.rs")
TOOLS = {"tool_choice": ("auto", "none", "required", "function"), "parallel_tool_calls": (True, False)}
REASONING = {"fields": ("effort",), "efforts": ("none", "minimal", "low", "medium", "high", "xhigh", "max")}

CAPABILITIES = (
    Capability(Weights, "--local-models-config", {"formats": ("gguf",), "checkpoint": "magnitude-nvfp4"},
               Evidence.probe("identify"),
               families=frozenset({"qwen4"})),
    Capability(Capacity, "fixed context", {"context_tokens": CONTEXT, "parallel": PARALLEL}, Evidence.probe("capacity")),
    Capability(ImageInput, "GGUF projector", {"max_pixels": 4194304, "checkpoint": "magnitude-nvfp4"},
               Evidence.probe("image_pixel_cap"), families=frozenset({"qwen4"})),
    Capability(Sampling, "request fields", {"fields": SAMPLING_FIELDS}, CHAT),
    Capability(Reasoning, "reasoning_effort", REASONING, Evidence.probe("reasoning")),
    Capability(Constraint, "response_format.grammar", {"kinds": ("grammar",), "dialects": ("gbnf",), "phases": ("all",)},
               Evidence.probe("constraint_script_grammar"), Guarantee.HARD),
    Capability(Constraint, "response_format", {"kinds": ("json_object",), "phases": ("answer",)},
               Evidence.probe("json_object"), Guarantee.HARD),
    Capability(ToolCalls, "tools", TOOLS, Evidence.probe("tool_calls")), SERIAL,
)


def _grammar_with_thinking(primitives) -> bool:
    grammar = any(isinstance(item, Constraint) and item.kind == "grammar" for item in primitives)
    return grammar and any(isinstance(item, Reasoning) and dict(item.values)["effort"] != REASONING_OFF
                           for item in primitives)


INCOMPATIBLE = (
    Incompatible(frozenset({ToolCalls, Constraint}), "native tools conflict with grammar and JSON output",
                 Evidence.doc("inference/engine/chat/src/templates.rs"), native_conflict),
    Incompatible(frozenset({Reasoning, Constraint}), "a custom grammar can suppress requested reasoning",
                 Evidence.probe("grammar_reasoning"), _grammar_with_thinking),
)
