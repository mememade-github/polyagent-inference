"""Probes against a running SGLang server at the declared release (ARCHITECTURE.md section 12).

Each probe is named by the evidence id that `v1_0_0.py` cites. None depends on a particular model.
"""
from __future__ import annotations

from typing import Callable, Mapping

from ..probe import (SCHEMA_FORMAT, SCHEMA_PROMPT, ProbeError, ProbeResult, ProbeTarget, get_json, guarded,
                     matches_schema, post_json, shown)
from ..output_probes import OutputProbes
from ..tool_probes import ToolProbes
from .adapter import SERVED_MODEL_NAME
from .v1_0_0 import MASK_BIAS

CHAT_TOKENS = 64
GENERATED_TOKENS = 16
MASK_PROMPT = "Write one short sentence about the sea."


def _answer(target: ProbeTarget, prompt: str, extra: Mapping[str, object]) -> dict:
    body = {"model": SERVED_MODEL_NAME, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "max_tokens": CHAT_TOKENS, **extra}
    return post_json(target, "/v1/chat/completions", body)


def _content(answer: Mapping[str, object]) -> str:
    return answer["choices"][0]["message"].get("content") or ""


# identify: GET /server_info reports the declared version, GET /model_info the loaded checkpoint folder.

def identify(target: ProbeTarget) -> ProbeResult:
    version = str(get_json(target, "/server_info").get("version", ""))
    model_path = str(get_json(target, "/model_info").get("model_path", ""))
    passed = version == target.release and model_path.endswith("/" + target.checkpoint)
    return ProbeResult("identify", passed, f"version={version} model_path={model_path}")


# capacity: the server runs with the profile's context length and number of running requests.

def capacity(target: ProbeTarget) -> ProbeResult:
    info = get_json(target, "/server_info")
    context, running = info.get("context_length"), info.get("max_running_requests")
    passed = context == target.context_tokens and running == target.parallel
    observation = (f"context_length={context} max_running_requests={running}; "
                   f"profile context_tokens={target.context_tokens} parallel={target.parallel}")
    return ProbeResult("capacity", passed, observation)


# token_mask: the ids of one greedy generation, masked as the adapter masks them, do not come back.
# The chat request's `return_output_ids_in_sglext` asks for the generated ids (the launch help of --return-output-ids);
# 1.0.0 returns them as one list per choice under the top-level `sglext.output_ids`.

def _generated_ids(target: ProbeTarget, logit_bias: Mapping[str, float]) -> list[int]:
    extra = {"max_tokens": GENERATED_TOKENS, "return_output_ids_in_sglext": True, "logit_bias": logit_bias}
    extension = _answer(target, MASK_PROMPT, extra).get("sglext") or {}
    if not extension.get("output_ids"):
        raise ProbeError(f"the answer's sglext held no output_ids; keys {sorted(extension)}")
    return list(extension["output_ids"][0])


def token_mask(target: ProbeTarget) -> ProbeResult:
    first = _generated_ids(target, {})
    second = _generated_ids(target, {str(token): MASK_BIAS for token in set(first)})
    repeated = sorted(set(first) & set(second))
    observation = f"masked {len(set(first))} ids, second generation {len(second)} ids, repeated {repeated}"
    return ProbeResult("token_mask", not repeated, observation)


# constraint_json_schema: response_format of type json_schema yields JSON with the required keys.

def constraint_json_schema(target: ProbeTarget) -> ProbeResult:
    constrained = _content(_answer(target, SCHEMA_PROMPT, {"response_format": SCHEMA_FORMAT}))
    control = _content(_answer(target, SCHEMA_PROMPT, {}))
    observation = (f"constrained {shown(constrained)} matches={matches_schema(constrained)}; "
                   f"control matches={matches_schema(control)}")
    return ProbeResult("constraint_json_schema", matches_schema(constrained), observation)


# tool_calls, tool_choice_required, tool_choice_function, tools_with_response_format: see `tool_probes.py`.
TOOLS = ToolProbes(SERVED_MODEL_NAME)
# logprobs, choices: see `output_probes.py`.
OUTPUT = OutputProbes(SERVED_MODEL_NAME)

PROBES: Mapping[str, Callable[[ProbeTarget], ProbeResult]] = {
    name: guarded(name, check) for name, check in (
        ("identify", identify), ("capacity", capacity), ("token_mask", token_mask),
        ("constraint_json_schema", constraint_json_schema),
        ("tool_calls", TOOLS.tool_calls), ("tool_choice_required", TOOLS.tool_choice_required),
        ("tool_choice_function", TOOLS.tool_choice_function),
        ("tools_with_response_format", TOOLS.tools_with_response_format),
        ("logprobs", OUTPUT.logprobs), ("choices", OUTPUT.choices))
}
