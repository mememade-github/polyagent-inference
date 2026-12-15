"""What a probe checks against, what it reports, and the HTTP helpers probes share (ARCHITECTURE.md section 12)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Callable

from ..core.primitives import ImageInput
from ..core.technique import Technique
from ..http import destination, OK_STATUS, request_json
from ..techniques.quality.script_guard import count_in, gbnf_outside, guarded_letters

PROBE_TIMEOUT_SECONDS = 300
CHAT_PATH = "/v1/chat/completions"
REFUSED_STATUS = 400
SHOWN_CHARACTERS = 60
SCHEMA_KEYS = ("name", "count")
SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}, "count": {"type": "integer"}},
          "required": list(SCHEMA_KEYS), "additionalProperties": False}
SCHEMA_FORMAT = {"type": "json_schema", "json_schema": {"name": "probe", "strict": True, "schema": SCHEMA}}
SCHEMA_PROMPT = "Name one animal and how many legs it has."
# The grammar script_guard emits for the scripts of the bundled profiles, and a prompt that pulls toward them.
GUARDED_SCRIPTS = ("han", "hiragana", "katakana")
SCRIPT_PROMPT = "Write two sentences in Chinese about the sea."
SPLIT_LETTERS_PROMPT = "Copy exactly once, with no other text or punctuation: ヅㄱ丂"


@dataclass(frozen=True)
class ProbeTarget:
    """A running engine and what its profile declares about it."""

    base_url: str
    release: str
    context_tokens: int
    parallel: int
    checkpoint: str            # the checkpoint's path below the models mount: "<folder>" or "<folder>/<file>"
    mask_folder: str           # host folder of the checkpoint's derived files, mounted into an engine that reads masks
    vocabulary: str = ""       # host path the checkpoint's vocabulary is read from, for probes that derive a mask
    images: ImageInput | None = None    # the profile's image input; None: a text-only launch
    techniques: frozenset[str] = frozenset()
    bearer_env: str | None = None

    def uses(self, technique: type[Technique]) -> bool:
        return technique.name in self.techniques


@dataclass(frozen=True)
class ProbeResult:
    probe: str
    passed: bool
    observation: str

    def line(self) -> str:
        verdict = "passed" if self.passed else "failed"
        return f"{self.probe}\t{verdict}\t{self.observation}"


class ProbeError(Exception):
    """The engine did not answer a probe as the probe expects."""


def get_json(target: ProbeTarget, path: str) -> dict:
    status, body = request_json("GET", destination(target.base_url + path, target.bearer_env), timeout=PROBE_TIMEOUT_SECONDS)
    if status != OK_STATUS or not isinstance(body, dict):
        raise ProbeError(f"GET {path} answered HTTP {status}")
    return body


def post_json(target: ProbeTarget, path: str, body: dict) -> dict:
    status, answer = request_json("POST", destination(target.base_url + path, target.bearer_env), body, timeout=PROBE_TIMEOUT_SECONDS)
    if status != OK_STATUS or not isinstance(answer, dict):
        raise ProbeError(f"POST {path} answered HTTP {status}: {str(answer)[:SHOWN_CHARACTERS]}")
    return answer


def shown(text: str) -> str:
    return json.dumps(text[:SHOWN_CHARACTERS], ensure_ascii=False)


def refused_for(status: int, answer: object, reason: str) -> bool:
    """The engine refused the request (HTTP 400) and its answer gives `reason`, not some other refusal."""
    if status != REFUSED_STATUS:
        return False
    if isinstance(answer, dict):
        error = answer.get("error", answer)
        answer = error.get("message") if isinstance(error, dict) else error
    return isinstance(answer, str) and reason in answer


def split_letters_result(control: str, text: str, banned) -> ProbeResult:
    """The two banned letters and allowed jamo span tokens on both Qwen4 packs under test."""
    before, after = (count_in(value, banned) for value in (control, text))
    passed = before > 0 and after == 0 and "ㄱ" in text
    return ProbeResult("constraint_script_grammar", passed, f"banned {before} -> {after}, kept jamo={'ㄱ' in text}")


def guarded(name: str, check: Callable[[ProbeTarget], ProbeResult]) -> Callable[[ProbeTarget], ProbeResult]:
    """A probe that reports an engine that answers unexpectedly as a failure, not as a crash."""
    def run(target: ProbeTarget) -> ProbeResult:
        try:
            return check(target)
        except (ProbeError, OSError, KeyError, IndexError, TypeError, ValueError) as problem:
            return ProbeResult(name, False, f"{type(problem).__name__}: {problem}")
    return run


def matches_schema(text: str) -> bool:
    try:
        parsed = json.loads(text, parse_float=Decimal)
    except (ValueError, InvalidOperation):
        return False
    if not isinstance(parsed, dict) or parsed.keys() != set(SCHEMA_KEYS):
        return False
    count = parsed["count"]
    is_integer = type(count) is int or (isinstance(count, Decimal) and count == count.to_integral_value())
    return isinstance(parsed["name"], str) and is_integer


def script_grammar() -> str:
    return gbnf_outside(guarded_letters(forbid=GUARDED_SCRIPTS).banned)


def script_grammar_result(content: str) -> ProbeResult:
    """Passed when the grammar bound a non-empty answer that holds none of the guarded scripts' characters."""
    forbidden = count_in(content, guarded_letters(forbid=GUARDED_SCRIPTS).banned)
    passed = bool(content.strip()) and forbidden == 0
    observation = f"forbidden characters {forbidden}; content {shown(content)}"
    return ProbeResult("constraint_script_grammar", passed, observation)
