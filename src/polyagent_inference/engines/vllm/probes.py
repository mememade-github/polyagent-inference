"""Probes against a running vLLM server (ARCHITECTURE.md section 12). Run on 0.35.0rc1.dev499+gf07ca0633 (section 12).

Each probe is named by what it checks; none depends on a particular model
beyond its having reasoning markers where a probe says so. The mask probes
write a mask file into the checkpoint's derived folder, which the engine
reads through its read-only mount, and remove it afterwards.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Callable, Mapping

from ...core.primitives import ArtifactRef
from ...launch.store import MARKERS_FILE, TAILS_FOLDER, Store
from ...models.vocabulary import read_vocabulary
from ...techniques.quality.script_guard import banned, count_in, guarded_letters, tail_rule
from ..probe import (CHAT_PATH, GUARDED_SCRIPTS, SCHEMA_FORMAT, SCRIPT_PROMPT, ProbeError, ProbeResult, ProbeTarget,
                     get_json, guarded, matches_schema, post_json, script_grammar, script_grammar_result, shown)
from ..image_probes import ImageProbes
from ..output_probes import OutputProbes
from ..tool_probes import ToolProbes
from .adapter import SERVED_MODEL_NAME, release_of
from .plugin import PHASE_KEYS

CHAT_TOKENS = 64
REASONING_TOKENS = 512
REASONING_OFF = {"reasoning_effort": "none"}
PROMPT = "Name one animal and how many legs it has."
OPEN_PROMPT = "Write two sentences about the sea."
PROBE_MASK = "probe-mask"
# Once a request has spent `thinking_token_budget` reasoning tokens, the worker forces the tokenized
# `reasoning_end_str` (`v1/worker/gpu/sample/thinking_budget.py`, `config/reasoning.py`). For the `qwen4` parser that
# string is `</think>` (`parser/qwen3.py` THINK_END, `parser/engine/parser_engine.py`): one token, the close marker.
# So at most the budget's number of reasoning tokens comes before the close marker.
BUDGET_TOKENS = 32
LONG_REASONING_PROMPT = "Is 391 a prime number? Check every divisor you need before you answer."


def _chat(target: ProbeTarget, prompt: str, extra: Mapping[str, object], tokens: int = CHAT_TOKENS) -> dict:
    body = {"model": SERVED_MODEL_NAME, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "max_tokens": tokens, **extra}
    return post_json(target, CHAT_PATH, body)["choices"][0]


def _content(choice: Mapping[str, object]) -> str:
    return choice["message"].get("content") or ""


def _reasoning(choice: Mapping[str, object]) -> str:
    message = choice["message"]
    return message.get("reasoning") or message.get("reasoning_content") or ""


# identify: GET /version reports the declared release, and the served model is the checkpoint's folder.

def identify(target: ProbeTarget) -> ProbeResult:
    version = str(get_json(target, "/version").get("version"))
    root = str(get_json(target, "/v1/models")["data"][0].get("root", ""))
    passed = release_of(version) == target.release and root.endswith("/" + target.checkpoint)
    return ProbeResult("identify", passed, f"version={version} root={root}")


# capacity: the served context length is the profile's; the API does not report the number of sequences.

def capacity(target: ProbeTarget) -> ProbeResult:
    length = get_json(target, "/v1/models")["data"][0].get("max_model_len")
    observation = (f"max_model_len={length}; profile context_tokens={target.context_tokens}; "
                   "the API does not report max-num-seqs, so parallel is not checked")
    return ProbeResult("capacity", length == target.context_tokens, observation)


# No probe sends input over a declared limit: on this engine the worker, not the frontend, checks the limits, and an
# over-limit request stops the engine (observed on 0.1.dev26393+gf247de72b). The adapter refuses it instead.

# Constraints, with reasoning off so that the whole output is the answer.

def constraint_json_schema(target: ProbeTarget) -> ProbeResult:
    content = _content(_chat(target, PROMPT, {"response_format": SCHEMA_FORMAT, **REASONING_OFF}))
    control = _content(_chat(target, PROMPT, REASONING_OFF))
    observation = f"constrained {shown(content)}; control matches={matches_schema(control)}"
    return ProbeResult("constraint_json_schema", matches_schema(content), observation)


def constraint_script_grammar(target: ProbeTarget) -> ProbeResult:
    """The GBNF grammar script_guard emits, in `structured_outputs.grammar`, keeps the guarded scripts out."""
    extra = {"structured_outputs": {"grammar": script_grammar()}, **REASONING_OFF}
    return script_grammar_result(_content(_chat(target, SCRIPT_PROMPT, extra)))


# constraint_phase: with the default launch option a constraint binds the answer, not the reasoning,
# on an output that reasons and on one that does not.

def constraint_phase(target: ProbeTarget) -> ProbeResult:
    reasoned = _chat(target, PROMPT, {"response_format": SCHEMA_FORMAT}, REASONING_TOKENS)
    direct = _chat(target, PROMPT, {"response_format": SCHEMA_FORMAT, **REASONING_OFF})
    free_reasoning = bool(_reasoning(reasoned)) and not matches_schema(_reasoning(reasoned))
    passed = free_reasoning and matches_schema(_content(reasoned)) and matches_schema(_content(direct))
    observation = (f"reasoning on: reasoning {shown(_reasoning(reasoned))} answer {shown(_content(reasoned))}; "
                   f"reasoning off: answer {shown(_content(direct))}")
    return ProbeResult("constraint_phase", passed, observation)


# token_mask_all / token_mask_answer: the ids of one greedy generation, masked through the plugin,
# do not come back in the masked phase.

def _generated(target: ProbeTarget, extra: Mapping[str, object]) -> list[int]:
    return _generated_from(target, OPEN_PROMPT, extra)


def _generated_from(target: ProbeTarget, prompt: str, extra: Mapping[str, object]) -> list[int]:
    choice = _chat(target, prompt, {"return_token_ids": True, **extra}, REASONING_TOKENS)
    ids = choice.get("token_ids")
    if not ids:
        raise ProbeError("the response holds no token_ids for return_token_ids")
    return list(ids)


def _markers(target: ProbeTarget) -> dict:
    return json.loads((Path(target.mask_folder) / MARKERS_FILE).read_text(encoding="utf-8"))


def _answer_part(ids: list[int], close: int) -> list[int]:
    """The ids after the last reasoning-close marker; all of them when there is none."""
    last = max((index for index, token in enumerate(ids) if token == close), default=-1)
    return ids[last + 1:]


def _masked_run(target: ProbeTarget, phase: str, masked: set[int], extra: Mapping[str, object]) -> list[int]:
    path = Path(target.mask_folder) / f"{PROBE_MASK}-{phase}-{uuid.uuid4().hex}.json"     # never a reused name
    path.write_text(json.dumps(sorted(masked)), encoding="utf-8")
    try:
        return _generated(target, {"vllm_xargs": {PHASE_KEYS[phase]: [path.stem]}, **extra})
    finally:
        path.unlink()


def token_mask_all(target: ProbeTarget) -> ProbeResult:
    markers = set(_markers(target).values())
    masked = set(_generated(target, REASONING_OFF)) - markers
    leaks = {label: sorted(masked & set(_masked_run(target, "all", masked, extra)))
             for label, extra in (("reasoning off", REASONING_OFF), ("reasoning on", {}))}
    observation = f"masked {len(masked)} ids; repeated: {leaks}"
    return ProbeResult("token_mask_all", not any(leaks.values()), observation)


def token_mask_answer(target: ProbeTarget) -> ProbeResult:
    markers = _markers(target)
    masked = set(_answer_part(_generated(target, {}), markers["close"])) - set(markers.values())
    reasoned = _masked_run(target, "answer", masked, {})
    direct = _masked_run(target, "answer", masked, REASONING_OFF)
    in_answer = sorted(masked & set(_answer_part(reasoned, markers["close"])))
    in_direct = sorted(masked & set(direct))
    in_reasoning = len(masked & set(reasoned[:len(reasoned) - len(_answer_part(reasoned, markers["close"]))]))
    observation = (f"masked {len(masked)} ids; repeated in answer: {in_answer}; with reasoning off: {in_direct}; "
                   f"masked ids inside reasoning (allowed): {in_reasoning}")
    return ProbeResult("token_mask_answer", not in_answer and not in_direct, observation)


# token_mask_byte_path: a banned letter spelled byte by byte through a lead byte it shares with permitted letters.
# The grammar admits only ア and ㄱ; the mask bans every token that holds ア, so ア can only come byte by byte
# (e3 82 a2), and e3 also starts ㄱ (e3 84 b1), which both modes below permit. The caller's logit_bias pulls toward the
# lone bytes of ア. Under the id mask alone (the control: what the plugin applies to a mask without a tail rule) a
# banned letter comes out; under the same mask with its tail rule none may, and ㄱ stays open, so no row is left
# without a token. The answer with the rule must hold ㄱ, so an empty or cut-short answer does not pass. Observed on
# 0.35.0rc1.dev499+gf07ca0633: logit_bias alone did not make the control take the path in forbid mode.
BYTE_PATH_TEXT = "ア"
BYTE_PATH_PERMITTED = "ㄱ"
BYTE_PATH_GRAMMAR = f'root ::= ("{BYTE_PATH_TEXT}" | "{BYTE_PATH_PERMITTED}")+'
BYTE_PATH_PROMPT = "Repeat exactly, with nothing else: アアアアアアアア"
BYTE_PATH_BIAS = 100           # the largest logit_bias the engine applies (D4)
BYTE_PATH_TOKENS = 24
BYTE_PATH_MODES = (("forbid", GUARDED_SCRIPTS), ("allow", ("hangul", "latin", "greek")))


def token_mask_byte_path(target: ProbeTarget) -> ProbeResult:
    vocabulary = read_vocabulary(target.vocabulary)
    bias = {str(vocabulary.index(bytes([byte]))): BYTE_PATH_BIAS for byte in BYTE_PATH_TEXT.encode("utf-8")}
    runs = {mode: _byte_path_run(target, vocabulary, guarded_letters(**{mode: names}), bias)
            for mode, names in BYTE_PATH_MODES}
    passed = all(control > 0 and with_rule == 0 and BYTE_PATH_PERMITTED in text
                 for control, with_rule, text in runs.values())
    observation = "; ".join(f"{mode}: banned letters {control} without the tail rule, {with_rule} with it "
                            f"({shown(text)})" for mode, (control, with_rule, text) in runs.items())
    return ProbeResult("token_mask_byte_path", passed, f"bias {bias}; {observation}")


def _byte_path_run(target: ProbeTarget, vocabulary: list[bytes], letters, bias: Mapping[str, int]):
    """Banned letters in the answer without and with the tail rule, and the answer with it."""
    ids = [token_id for token_id, token in enumerate(vocabulary) if banned(token, letters)]
    extra = {"logit_bias": bias, "structured_outputs": {"grammar": BYTE_PATH_GRAMMAR}, **REASONING_OFF}
    control = _masked_answer(target, ids, None, extra)
    with_rule = _masked_answer(target, ids, tail_rule(vocabulary, letters), extra)
    return count_in(control, letters.banned), count_in(with_rule, letters.banned), with_rule


def _masked_answer(target: ProbeTarget, ids: list[int], tails: Mapping | None, extra: Mapping[str, object]) -> str:
    key = f"{PROBE_MASK}-bytes-{uuid.uuid4().hex}"                                        # never a reused name
    mask = ArtifactRef(key, str(Path(target.mask_folder) / f"{key}.json"))
    paths = [Path(mask.path)]
    paths[0].write_text(json.dumps(ids), encoding="utf-8")
    if tails:
        paths.append(Store.companion(mask, TAILS_FOLDER, lambda: tails))
    try:
        request = {"vllm_xargs": {PHASE_KEYS["all"]: [mask.key]}, **extra}
        return _content(_chat(target, BYTE_PATH_PROMPT, request, BYTE_PATH_TOKENS))
    finally:
        for path in paths:
            path.unlink()


# reasoning_field: which response field carries the reasoning.

def reasoning_field(target: ProbeTarget) -> ProbeResult:
    message = _chat(target, PROMPT, {}, REASONING_TOKENS)["message"]
    fields = [name for name in ("reasoning", "reasoning_content") if message.get(name)]
    return ProbeResult("reasoning_field", bool(fields), f"fields with reasoning: {fields}")


# reasoning_budget: with `thinking_token_budget` the reasoning is present and ends within the budget, while the same
# request without a budget reasons longer than the budget.

def _reasoning_ids(target: ProbeTarget, extra: Mapping[str, object]) -> list[int]:
    """The generated ids before the reasoning-close marker, without the open marker; all of them when the reasoning
    did not close."""
    markers = _markers(target)
    ids = _generated_from(target, LONG_REASONING_PROMPT, extra)
    end = ids.index(markers["close"]) if markers["close"] in ids else len(ids)
    return [token for token in ids[:end] if token != markers["open"]]


def reasoning_budget(target: ProbeTarget) -> ProbeResult:
    budgeted = len(_reasoning_ids(target, {"thinking_token_budget": BUDGET_TOKENS}))
    free = len(_reasoning_ids(target, {}))
    passed = 0 < budgeted <= BUDGET_TOKENS < free
    observation = f"budget {BUDGET_TOKENS}: {budgeted} reasoning tokens; without a budget: {free}"
    return ProbeResult("reasoning_budget", passed, observation)


# tool_calls, tool_choice_required, tool_choice_function, parallel_tool_calls_false, tools_with_response_format:
# see `tool_probes.py`.
TOOLS = ToolProbes(SERVED_MODEL_NAME)
# logprobs, choices, choices_greedy: see `output_probes.py`; the image probes: `image_probes.py`. Reasoning off, so
# that the answer comes within their few tokens.
OUTPUT = OutputProbes(SERVED_MODEL_NAME, REASONING_OFF)
IMAGES = ImageProbes(SERVED_MODEL_NAME, REASONING_OFF)

PROBES: Mapping[str, Callable[[ProbeTarget], ProbeResult]] = {
    name: guarded(name, check) for name, check in (
        ("identify", identify), ("capacity", capacity),
        ("constraint_json_schema", constraint_json_schema), ("constraint_script_grammar", constraint_script_grammar),
        ("constraint_phase", constraint_phase),
        ("token_mask_all", token_mask_all), ("token_mask_answer", token_mask_answer),
        ("token_mask_byte_path", token_mask_byte_path),
        ("reasoning_field", reasoning_field), ("reasoning_budget", reasoning_budget),
        ("tool_calls", TOOLS.tool_calls), ("tool_choice_required", TOOLS.tool_choice_required),
        ("tool_choice_function", TOOLS.tool_choice_function),
        ("parallel_tool_calls_false", TOOLS.parallel_tool_calls_false),
        ("tools_with_response_format", TOOLS.tools_with_response_format),
        ("logprobs", OUTPUT.logprobs), ("choices", OUTPUT.choices), ("choices_greedy", OUTPUT.choices_greedy))
}
IMAGE_PROBES: Mapping[str, Callable[[ProbeTarget], ProbeResult]] = {
    name: guarded(name, check) for name, check in (
        ("image_colours", IMAGES.image_colours), ("image_count_limit", IMAGES.image_count_limit),
        ("image_pixel_cap", IMAGES.image_pixel_cap))
}
TEXT_ONLY_PROBES: Mapping[str, Callable[[ProbeTarget], ProbeResult]] = {
    "image_refused": guarded("image_refused", IMAGES.image_refused)}
