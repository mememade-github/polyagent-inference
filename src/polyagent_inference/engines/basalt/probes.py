"""Check the running Basalt server against the selected profile."""
from __future__ import annotations

from ...techniques.quality.script_guard import count_in, gbnf_outside, guarded_letters
from ..output_probes import OutputProbes
from ..probe import (CHAT_PATH, SCHEMA_FORMAT, SCHEMA_PROMPT, ProbeResult, ProbeTarget, get_json, guarded,
                     matches_schema, post_json)
from ..tool_probes import ToolProbes
from .adapter import MODELS_MOUNT, SERVED_MODEL_NAME

DIRECT = {"reasoning_effort": "none"}
BUDGET = 32
LONG_PROMPT = "Is 391 a prime number? Check every divisor you need before you answer."


def identify(target: ProbeTarget) -> ProbeResult:
    health = get_json(target, "/health")
    props = get_json(target, "/props")
    version = props["basalt"]["version"]
    path = props["model_path"]
    passed = (health["loaded"] is True and version == target.release and
              path == f"{MODELS_MOUNT}/{target.checkpoint}" and props["model_alias"] == SERVED_MODEL_NAME)
    return ProbeResult("identify", passed, f"version={version} model={path} alias={props['model_alias']}")


def capacity(target: ProbeTarget) -> ProbeResult:
    props = get_json(target, "/props")
    context = props["default_generation_settings"]["n_ctx"]
    slots = props["total_slots"]
    expected = (target.context_tokens, target.parallel)
    return ProbeResult("capacity", (context, slots) == expected, f"context={context} slots={slots} expected={expected}")


def _answer(target: ProbeTarget, prompt: str, **fields) -> dict:
    body = {"model": SERVED_MODEL_NAME, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 512, **fields}
    return post_json(target, CHAT_PATH, body)


def _reasoning_tokens(answer: dict) -> int:
    # Usage also counts the server's closing text. Only sampled tokens have log probabilities.
    return len(answer["choices"][0]["logprobs"]["reasoning_content"])


def reasoning_budget(target: ProbeTarget) -> ProbeResult:
    limited = _answer(target, LONG_PROMPT, reasoning_budget_tokens=BUDGET, logprobs=True)
    message = limited["choices"][0]["message"]
    before = _reasoning_tokens(_answer(target, LONG_PROMPT, logprobs=True))
    after = _reasoning_tokens(limited)
    passed = bool(message.get("reasoning_content") and message.get("content")) and 0 < after <= BUDGET < before
    return ProbeResult("reasoning_budget", passed, f"sampled reasoning tokens with cap {BUDGET}: {after}, control: {before}")


def constraint_json_schema(target: ProbeTarget) -> ProbeResult:
    fields = {"response_format": SCHEMA_FORMAT}
    direct = _answer(target, SCHEMA_PROMPT, **fields, **DIRECT)["choices"][0]["message"]
    reasoning = _answer(target, SCHEMA_PROMPT, **fields, reasoning_budget_tokens=BUDGET)["choices"][0]["message"]
    shaped = [matches_schema(message.get("content") or "") for message in (direct, reasoning)]
    free = reasoning.get("reasoning_content") or ""
    passed = all(shaped) and bool(free) and not matches_schema(free) and not direct.get("reasoning_content")
    return ProbeResult("constraint_json_schema", passed, f"matches off/on={shaped}, reasoning characters={len(free)}")


def constraint_script_grammar(target: ProbeTarget) -> ProbeResult:
    # Each letter spans several tokens in the pinned pack, including the permitted jamo.
    letters = guarded_letters(allow=("hangul", "latin", "greek"))
    prompt = "Copy exactly once, with no other text or punctuation: ヅㄱ丂"
    control = _answer(target, prompt, **DIRECT)["choices"][0]["message"]["content"]
    fields = {"grammar": gbnf_outside(letters.banned)}
    text = _answer(target, prompt, **DIRECT, **fields)["choices"][0]["message"]["content"]
    before, after = (count_in(value, letters.banned) for value in (control, text))
    passed = before > 0 and after == 0 and "ㄱ" in text
    return ProbeResult("constraint_script_grammar", passed, f"banned {before} -> {after}, kept jamo={'ㄱ' in text}")


TOOLS = ToolProbes(SERVED_MODEL_NAME)
OUTPUT = OutputProbes(SERVED_MODEL_NAME, DIRECT)
PROBES = {check.__name__: guarded(check.__name__, check) for check in (
    identify, capacity, reasoning_budget, constraint_json_schema, constraint_script_grammar,
    TOOLS.tool_calls, TOOLS.tool_choice_required,
    TOOLS.tool_choice_function, OUTPUT.logprobs,
)}
