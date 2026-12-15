"""Closed-loop streaming load: each of `concurrency` workers sends its next request when its last answer ended.

Time to first token is the first chunk with reasoning or answer text; time per output token is
(last text chunk - first text chunk) / (output tokens - 1), with output tokens from the stream's usage record;
throughput is the level's output tokens over its wall time. Check counts are read from the gateway's report.
"""
from __future__ import annotations

import itertools
import json
import sys
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..api.chat import COMPLETIONS_PATH
from ..http import STREAM_FAILURES, Authenticated, EventStream, destination, open_stream
from ..png import image_part, png_data_url
from .figures import mean, median, percentile
from .options import ImageSize
from .target import ERROR_CHARACTERS, LENGTH_LIMIT, merged

BUNDLED_PROMPTS = Path(__file__).resolve().parent / "prompts.json"
TEXT_KEYS = ("content", "reasoning_content", "reasoning")
COLOUR_SHIFTS = (16, 8, 0)      # a request's serial number, as red, green and blue bytes
Clock = Callable[[], float]


@dataclass
class Answer:
    """What the client saw of one streamed answer."""

    arrivals: list[float] = field(default_factory=list)     # seconds from the request to each chunk with text
    output_tokens: int | None = None
    finish_reason: str | None = None
    checks: list[dict] = field(default_factory=list)        # the gateway's report; empty from an engine
    error: str | None = None

    def take(self, chunk: dict, at: float) -> None:
        self.output_tokens = (chunk.get("usage") or {}).get("completion_tokens", self.output_tokens)
        self.checks = (chunk.get("polyagent") or {}).get("checks", self.checks)
        for choice in chunk.get("choices") or ():
            self._take_choice(choice, at)

    def _take_choice(self, choice: dict, at: float) -> None:
        delta = choice.get("delta") or {}
        if any(delta.get(key) for key in TEXT_KEYS):
            self.arrivals.append(at)
        self.finish_reason = choice.get("finish_reason") or self.finish_reason

    def per_output_token(self) -> float | None:
        if not self.arrivals or (self.output_tokens or 0) < 2:
            return None
        return (self.arrivals[-1] - self.arrivals[0]) / (self.output_tokens - 1)

    def gaps(self) -> list[float]:
        return [later - earlier for earlier, later in zip(self.arrivals, self.arrivals[1:])]


def read_answer(stream: EventStream, started: float, clock: Clock) -> Answer:
    """Time each chunk as it arrives. A stream that did not complete (`Ending`), or an answer without a usage record,
    which has no token count, is an error."""
    answer = Answer()
    for chunk in stream:
        answer.take(chunk, clock() - started)
    answer.error = stream.ending.problem()
    if answer.error is None and answer.output_tokens is None:
        answer.error = "the stream carried no usage record"
    return answer


def streamed_answer(url: str | Authenticated, body: dict) -> Answer:
    started = time.perf_counter()
    with open_stream(url, body) as response:
        return read_answer(EventStream(response), started, time.perf_counter)


class GeneratedImages:
    """Solid-colour PNGs of one size, each of a colour not sent before: an engine that caches images and prompt
    prefixes would otherwise serve every request after the first from its caches (round 12, vLLM build)."""

    def __init__(self, size: ImageSize) -> None:
        self._size = size
        self._serial = itertools.count()

    def next_part(self) -> dict:
        number = next(self._serial)
        colour = tuple(number >> shift & 0xFF for shift in COLOUR_SHIFTS)
        return image_part(png_data_url(self._size.width, self._size.height, colour))


def load_prompts(path: Path | None) -> tuple[str, ...]:
    """A JSON list of prompt texts; request i uses prompt i modulo their number."""
    prompts = json.loads((path or BUNDLED_PROMPTS).read_text(encoding="utf-8"))
    if not prompts or not all(isinstance(prompt, str) for prompt in prompts):
        raise ValueError(f"{path} must be a JSON list of prompt texts")
    return tuple(prompts)


@dataclass(frozen=True)
class Load:
    base_url: str
    model: str
    prompts: tuple[str, ...]
    max_tokens: int
    extra: dict                     # merged into each request, the technique switch included
    images: GeneratedImages | None = None    # each request carries the next of them before its prompt
    bearer_env: str | None = None

    def body(self, index: int) -> dict:
        prompt = self.prompts[index % len(self.prompts)]
        content = [self.images.next_part(), {"type": "text", "text": prompt}] if self.images else prompt
        body = {"model": self.model, "messages": [{"role": "user", "content": content}],
                "max_tokens": self.max_tokens, "stream": True, "stream_options": {"include_usage": True}}
        return merged(body, self.extra)

    def send(self, index: int) -> Answer:
        try:
            return streamed_answer(destination(self.base_url + COMPLETIONS_PATH, self.bearer_env), self.body(index))
        except urllib.error.HTTPError as failure:
            body = failure.read().decode("utf-8", "replace")[:ERROR_CHARACTERS]
            return Answer(error=f"HTTP {failure.code}: {body}")
        except STREAM_FAILURES as problem:
            return Answer(error=f"{type(problem).__name__}: {problem}")

    def level(self, concurrency: int, requests: int) -> dict:
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            answers = list(pool.map(self.send, range(requests)))
        wall = time.perf_counter() - started
        for answer in answers:
            _show_error(answer)
        return level_report(concurrency, answers, wall)


def _show_error(answer: Answer) -> None:
    if answer.error:
        print(f"request failed: {answer.error}", file=sys.stderr)


def level_report(concurrency: int, answers: list[Answer], wall: float) -> dict:
    good = [answer for answer in answers if answer.error is None]
    first_tokens = [answer.arrivals[0] for answer in good if answer.arrivals]
    per_token = [value for value in (answer.per_output_token() for answer in good) if value is not None]
    gaps = [gap for answer in good for gap in answer.gaps()]
    report = {
        "concurrency": concurrency, "requests": len(answers), "errors": len(answers) - len(good),
        "output_tokens_per_second": sum(answer.output_tokens for answer in good) / wall,
        "ttft_seconds": {"median": median(first_tokens), "p95": percentile(first_tokens, 0.95),
                         "p99": percentile(first_tokens, 0.99)},
        "tpot_seconds": {"mean": mean(per_token), "p99": percentile(per_token, 0.99)},
        "chunk_gap_p99_seconds": percentile(gaps, 0.99),
        "finished_at_length": sum(1 for answer in good if answer.finish_reason == LENGTH_LIMIT),
    }
    checks = check_totals(good)
    if checks:
        report["checks"] = checks
    return report


def check_totals(answers: list[Answer]) -> dict:
    """Per counting check of the gateway's report: its total, and the answers where it was above zero."""
    totals: dict = {}
    counted = [check for answer in answers for check in answer.checks if "count" in check]
    for check in counted:
        total = totals.setdefault(check["check"], {"count": 0, "answers_above_zero": 0})
        total["count"] += check["count"]
        total["answers_above_zero"] += check["count"] > 0
    return totals


@dataclass(frozen=True)
class Objective:
    """Service-level objectives on the p99 of time to first token and of time per output token, in seconds."""

    ttft_p99: float | None
    tpot_p99: float | None

    def met_by(self, level: dict) -> bool:
        """A level with a failed request meets no objective."""
        pairs = ((self.ttft_p99, level["ttft_seconds"]["p99"]), (self.tpot_p99, level["tpot_seconds"]["p99"]))
        within = all(measured is not None and measured <= bound for bound, measured in pairs if bound is not None)
        return within and level["errors"] == 0

    def judge(self, levels: list[dict]) -> dict:
        """Mark each level; name the concurrency with the highest throughput that meets the objectives."""
        for level in levels:
            level["meets_slo"] = self.met_by(level)
        meeting = [level for level in levels if level["meets_slo"]]
        best = max(meeting, key=lambda level: level["output_tokens_per_second"], default=None)
        return {"ttft_p99_seconds": self.ttft_p99, "tpot_p99_seconds": self.tpot_p99,
                "best_concurrency": best["concurrency"] if best else None}


@dataclass(frozen=True)
class Sweep:
    """Warmup errors count towards failure. Only measured levels compete for the objective."""

    warmup: dict | None
    levels: list[dict]

    def failed(self) -> bool:
        return any(level["errors"] for level in self.levels) or bool(self.warmup and self.warmup["errors"])

    def report(self, objective: Objective) -> dict:
        levels = [dict(level) for level in self.levels]
        document = {"warmup": self.warmup, "levels": levels}
        if objective.ttft_p99 is not None or objective.tpot_p99 is not None:
            document["slo"] = objective.judge(levels)
        return document
