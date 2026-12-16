"""Check the running Basalt server against the selected profile."""
from __future__ import annotations

from ...http import request_json
from ...techniques.quality.script_guard import ScriptGuard, gbnf_outside, guarded_letters
from ..image_probes import ImageProbes
from ..output_probes import OutputProbes
from ..probe import (CHAT_PATH, PROBE_TIMEOUT_SECONDS, SCHEMA_FORMAT, SCHEMA_PROMPT, ProbeResult, ProbeTarget, get_json, guarded,
                     SPLIT_LETTERS_PROMPT, matches_schema, post_json, refused_for, split_letters_result)
from ..tool_probes import probe_serial, ONE_CALL_PROMPT, WEATHER, ToolProbes, calls_of, well_formed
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
    fields = {"grammar": gbnf_outside(letters.banned)}
    if not target.uses(ScriptGuard):
        return _grammar_disabled(target, fields)
    control = _answer(target, SPLIT_LETTERS_PROMPT, **DIRECT)["choices"][0]["message"]["content"]
    text = _answer(target, SPLIT_LETTERS_PROMPT, **DIRECT, **fields)["choices"][0]["message"]["content"]
    return split_letters_result(control, text, letters.banned)


def _grammar_disabled(target: ProbeTarget, fields: dict) -> ProbeResult:
    body = {"model": SERVED_MODEL_NAME, "messages": [{"role": "user", "content": "Hi"}], **fields}
    status, answer = request_json("POST", target.base_url + CHAT_PATH, body, timeout=PROBE_TIMEOUT_SECONDS)
    passed = refused_for(status, answer, "start the server with --gbnf-grammar on")
    return ProbeResult("constraint_script_grammar", passed, f"no guard configured, grammar request HTTP {status}")


def tools_with_response_format(target: ProbeTarget) -> ProbeResult:
    fields = {"tools": [WEATHER], "tool_choice": "auto", "response_format": SCHEMA_FORMAT, **DIRECT}
    tool = _answer(target, ONE_CALL_PROMPT, **fields)["choices"][0]
    prompt = 'Do not call tools. Output only the JSON object {"x":7}.'
    answer = _answer(target, prompt, **fields)["choices"][0]
    calls = calls_of(tool)
    parsed = bool(calls) and all(map(well_formed, calls)) and tool["finish_reason"] == "tool_calls"
    shaped = not calls_of(answer) and matches_schema(answer["message"].get("content") or "")
    return ProbeResult("tools_with_response_format", parsed and shaped, f"parsed call={parsed}, schema answer={shaped}")


def serial_grammar(target: ProbeTarget) -> ProbeResult:
    if not target.uses(ScriptGuard):
        check = _grammar_disabled(target, {"grammar": 'root ::= "OK"'})
        return ProbeResult("serial_grammar", check.passed, check.observation)
    return probe_serial(target, SERVED_MODEL_NAME, "grammar")


TOOLS = ToolProbes(SERVED_MODEL_NAME)
IMAGES = ImageProbes(SERVED_MODEL_NAME, DIRECT)
IMAGE_PROBES = {check.__name__: guarded(check.__name__, check) for check in (
    IMAGES.image_colours, IMAGES.image_pixel_cap,
)}
OUTPUT = OutputProbes(SERVED_MODEL_NAME, DIRECT)
PROBES = {check.__name__: guarded(check.__name__, check) for check in (
    identify, capacity, reasoning_budget, constraint_json_schema, constraint_script_grammar,
    serial_grammar, TOOLS.tool_calls, TOOLS.tool_choice_required,
    TOOLS.tool_choice_function, tools_with_response_format, OUTPUT.logprobs,
)}
