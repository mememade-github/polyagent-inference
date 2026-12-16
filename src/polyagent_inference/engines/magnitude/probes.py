"""Check ICN discovery, effective serving settings and real generation."""
from __future__ import annotations

import json

from ...techniques.quality.script_guard import gbnf_outside, guarded_letters
from ..image_probes import ImageProbes
from ..probe import (CHAT_PATH, SPLIT_LETTERS_PROMPT, ProbeResult, ProbeTarget, get_json, guarded, post_json,
                     split_letters_result)
from ..tool_probes import probe_serial, ToolProbes
from . import v0_3_33 as release
from .adapter import MODELS


def identify(target: ProbeTarget) -> ProbeResult:
    health = get_json(target, "/health")
    found, = get_json(target, "/api/v1/local-models")["models"]
    path = found["state"]["installation"]["primaryPath"]
    matches = (health["nativeBuild"] == release.BUILD and health["ready"] and target.release == release.RELEASE
               and found["modelId"] == release.MODEL and path == f"{MODELS}/{target.checkpoint}")
    return ProbeResult("identify", matches, f"build={health['nativeBuild']} model={found['modelId']} path={path}")


def capacity(target: ProbeTarget) -> ProbeResult:
    model, = get_json(target, "/v1/models")["data"]
    found, = get_json(target, "/api/v1/local-models")["models"]
    context = model["context_length"]
    passes = (model["id"] == release.MODEL and context == target.context_tokens and not found.get("drafter")
              and found["contextChoice"] == {"_tag": "Fixed", "tokens": context})
    return ProbeResult("capacity", passes, f"context={context}, drafter={bool(found.get('drafter'))}")


def _message(target: ProbeTarget, text: str, effort: str, **fields) -> dict:
    prompt = {"role": "user", "content": text}
    body = {"model": release.MODEL, "messages": [prompt], "temperature": 0, "max_tokens": 256,
            "reasoning_effort": effort, **fields}
    return post_json(target, CHAT_PATH, body)["choices"][0]["message"]


def reasoning(target: ProbeTarget) -> ProbeResult:
    prompt = "Is 391 prime? Give the answer and its factors."
    direct = _message(target, prompt, "none")
    thinking = _message(target, prompt, "high")
    counts = [len(message.get("reasoning_content") or "") for message in (direct, thinking)]
    passed = bool(direct.get("content")) and counts[0] == 0 and counts[1] > 0
    return ProbeResult("reasoning", passed, f"reasoning characters, none/high={counts}")


def _grammar_pair(target: ProbeTarget, effort: str, banned) -> tuple[dict, dict]:
    grammar = {"type": "grammar", "grammar": gbnf_outside(banned)}
    control = _message(target, SPLIT_LETTERS_PROMPT, effort)
    limited = _message(target, SPLIT_LETTERS_PROMPT, effort, response_format=grammar)
    return control, limited


def constraint_script_grammar(target: ProbeTarget) -> ProbeResult:
    banned = guarded_letters(allow=("hangul", "latin", "greek")).banned
    control, limited = _grammar_pair(target, "none", banned)
    return split_letters_result(control["content"], limited["content"], banned)


def grammar_reasoning(target: ProbeTarget) -> ProbeResult:
    """Repeat the same request with thinking enabled to check the declared conflict."""
    banned = guarded_letters(allow=("hangul", "latin", "greek")).banned
    control, limited = _grammar_pair(target, "high", banned)
    before, after = (len(message.get("reasoning_content") or "") for message in (control, limited))
    passed = before > 0 and after == 0 and bool(limited.get("content"))
    return ProbeResult("grammar_reasoning", passed, f"high effort reasoning characters {before} -> {after}")


def json_object(target: ProbeTarget) -> ProbeResult:
    prompt = "Return only an array [1,2]."
    control = _message(target, prompt, "none")
    limited = _message(target, prompt, "none", response_format={"type": "json_object"})
    before = json.loads(control["content"])
    after = json.loads(limited["content"])
    passed = isinstance(before, list) and isinstance(after, dict)
    return ProbeResult("json_object", passed, f"array request: {type(before).__name__} -> {type(after).__name__}")


def serial_grammar(target: ProbeTarget) -> ProbeResult:
    return probe_serial(target, release.MODEL, "response_format")


IMAGES = ImageProbes(release.MODEL, {"reasoning_effort": "none"})
IMAGE_PROBES = {check.__name__: guarded(check.__name__, check) for check in (
    IMAGES.image_colours, IMAGES.image_pixel_cap,
)}
TOOLS = ToolProbes(release.MODEL)
PROBES = {check.__name__: guarded(check.__name__, check) for check in (
    identify, capacity, reasoning, constraint_script_grammar, grammar_reasoning, json_object,
    serial_grammar, TOOLS.tool_calls, TOOLS.tool_choice_required,
    TOOLS.tool_choice_function, TOOLS.parallel_tool_calls_false,
)}
