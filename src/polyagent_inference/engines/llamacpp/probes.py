"""Probes against a running llama.cpp server at the declared release (ARCHITECTURE.md section 12).

Each probe is named by the evidence id that `b13043.py` cites. None depends on a
particular model: the prompts ask for nothing a model must know.
"""
from __future__ import annotations

from typing import Callable, Mapping

from ..probe import (SCHEMA_FORMAT, SCHEMA_PROMPT, SCRIPT_PROMPT, ProbeError, ProbeResult, ProbeTarget,
                     get_json, guarded, matches_schema, post_json, script_grammar, script_grammar_result, shown)
from ..output_probes import OutputProbes
from ..tool_probes import ToolProbes

GENERATED_TOKENS = 16
CHAT_TOKENS = 64


def _chat(target: ProbeTarget, prompt: str, extra: Mapping[str, object]) -> str:
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": CHAT_TOKENS, **extra}
    answer = post_json(target, "/v1/chat/completions", body)
    return answer["choices"][0]["message"].get("content") or ""


# identify: GET /props reports the declared build and the loaded checkpoint.

def identify(target: ProbeTarget) -> ProbeResult:
    props = get_json(target, "/props")
    build = str(props.get("build_info", ""))
    model_path = str(props.get("model_path", ""))
    passed = build.split("-", 1)[0] == target.release and model_path.endswith("/" + target.checkpoint)
    return ProbeResult("identify", passed, f"build_info={build} model_path={model_path}")


# capacity: the launch with --ctx-size = context x parallel gives every slot the profile's context_tokens.

def capacity(target: ProbeTarget) -> ProbeResult:
    props = get_json(target, "/props")
    slot_context = props["default_generation_settings"]["n_ctx"]
    slots = props["total_slots"]
    passed = slot_context == target.context_tokens and slots == target.parallel
    observation = (f"per-slot n_ctx={slot_context} total_slots={slots}; "
                   f"profile context_tokens={target.context_tokens} parallel={target.parallel}")
    return ProbeResult("capacity", passed, observation)


# token_mask: the ids of one greedy generation, masked with `false`, do not come back.
# The chat endpoint of this release does not return `tokens` for `return_tokens`, so this uses /completion.

MASK_PROMPT = "Write one short sentence about the sea."


def _generated_ids(target: ProbeTarget, logit_bias: list) -> list[int]:
    body = {"prompt": MASK_PROMPT, "temperature": 0, "n_predict": GENERATED_TOKENS, "return_tokens": True,
            "logit_bias": logit_bias}
    tokens = post_json(target, "/completion", body).get("tokens")
    if not tokens:
        raise ProbeError("/completion returned no token ids with return_tokens")
    return list(tokens)


def token_mask(target: ProbeTarget) -> ProbeResult:
    first = _generated_ids(target, [])
    second = _generated_ids(target, [[token, False] for token in sorted(set(first))])
    repeated = sorted(set(first) & set(second))
    observation = f"masked {len(set(first))} ids, second generation {len(second)} ids, repeated {repeated}"
    return ProbeResult("token_mask", not repeated, observation)


# constraint_json_schema: response_format of type json_schema yields JSON with the required keys.

def constraint_json_schema(target: ProbeTarget) -> ProbeResult:
    constrained = _chat(target, SCHEMA_PROMPT, {"response_format": SCHEMA_FORMAT})
    control = _chat(target, SCHEMA_PROMPT, {})
    observation = (f"constrained {shown(constrained)} matches={matches_schema(constrained)}; "
                   f"control matches={matches_schema(control)}")
    return ProbeResult("constraint_json_schema", matches_schema(constrained), observation)


# constraint_script_grammar: the GBNF grammar script_guard emits keeps the guarded scripts out.

def constraint_script_grammar(target: ProbeTarget) -> ProbeResult:
    return script_grammar_result(_chat(target, SCRIPT_PROMPT, {"grammar": script_grammar()}))


# tool_calls, tools_with_response_format: see `tool_probes.py`. The server reads no model name, and refuses tools
# with `response_format` (L14).
TOOLS = ToolProbes(None, "Cannot use response_format or json_schema with tools.")
# logprobs, choices: see `output_probes.py`.
OUTPUT = OutputProbes(None)

PROBES: Mapping[str, Callable[[ProbeTarget], ProbeResult]] = {
    name: guarded(name, check) for name, check in (
        ("identify", identify), ("capacity", capacity), ("token_mask", token_mask),
        ("constraint_json_schema", constraint_json_schema), ("constraint_script_grammar", constraint_script_grammar),
        ("tool_calls", TOOLS.tool_calls), ("tools_with_response_format", TOOLS.tools_with_response_format),
        ("logprobs", OUTPUT.logprobs), ("choices", OUTPUT.choices))
}
