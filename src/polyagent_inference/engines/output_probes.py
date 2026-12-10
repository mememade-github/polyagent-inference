"""Probes of log-probabilities and of several choices against an engine (ARCHITECTURE.md section 12).

- `logprobs`: with `logprobs` and `top_logprobs` 2, the answer carries one entry per generated token, each with a
  log-probability and two alternatives;
- `choices`: `n` 2 at temperature 0.7 gives two choices, indexed 0 and 1;
- `choices_greedy`: `n` 2 at temperature 0 is refused for that reason (the vLLM build's message, round 12); run only
  where a release declares that combination.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from ..http import request_json
from .probe import CHAT_PATH, PROBE_TIMEOUT_SECONDS, ProbeResult, ProbeTarget, post_json, refused_for, shown

PROMPT = "Write one short sentence about the sea."
ANSWER_TOKENS = 8
ALTERNATIVES = 2
CHOICES = 2
SAMPLED = 0.7
GREEDY_REFUSAL = "n must be 1 when using greedy sampling"


@dataclass(frozen=True)
class OutputProbes:
    """The probes, for an engine that serves its model under `model`; `extra` goes into every request."""

    model: str | None
    extra: Mapping[str, object] = field(default_factory=dict)

    def _body(self, fields: Mapping[str, object]) -> dict:
        named = {"model": self.model} if self.model else {}
        return {**named, "messages": [{"role": "user", "content": PROMPT}], "max_tokens": ANSWER_TOKENS,
                **self.extra, **fields}

    def logprobs(self, target: ProbeTarget) -> ProbeResult:
        answer = post_json(target, CHAT_PATH, self._body({"temperature": 0, "logprobs": True,
                                                          "top_logprobs": ALTERNATIVES}))
        entries = (answer["choices"][0].get("logprobs") or {}).get("content") or []
        complete = [entry for entry in entries if "logprob" in entry and len(entry["top_logprobs"]) == ALTERNATIVES]
        tokens = answer["usage"]["completion_tokens"]
        passed = bool(entries) and len(complete) == len(entries) == tokens
        return ProbeResult("logprobs", passed, f"{len(entries)} entries, {len(complete)} complete, {tokens} tokens")

    def choices(self, target: ProbeTarget) -> ProbeResult:
        answer = post_json(target, CHAT_PATH, self._body({"temperature": SAMPLED, "n": CHOICES}))
        indexes = sorted(choice["index"] for choice in answer["choices"])
        return ProbeResult("choices", indexes == list(range(CHOICES)), f"choice indexes {indexes}")

    def choices_greedy(self, target: ProbeTarget) -> ProbeResult:
        body = self._body({"temperature": 0, "n": CHOICES})
        status, answer = request_json("POST", target.base_url + CHAT_PATH, body, timeout=PROBE_TIMEOUT_SECONDS)
        return ProbeResult("choices_greedy", refused_for(status, answer, GREEDY_REFUSAL),
                           f"HTTP {status} {shown(str(answer))}")
