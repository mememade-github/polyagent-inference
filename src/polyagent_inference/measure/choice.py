"""Multiple-choice evaluation on the operator's own questions, and the paired comparison of two runs.

Questions are JSON lines with `id`, `question`, `options` (four texts) and `answer` (a letter A to D).
Each question is one non-streaming request asking for the option letter only.
"""
from __future__ import annotations

import math
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path

from ..api.chat import COMPLETIONS_PATH, engine_message
from ..http import OK_STATUS, destination, request_json, unfinished_choices
from .figures import mean
from .target import LENGTH_LIMIT, merged, read_json_lines

LETTERS = ("A", "B", "C", "D")
INSTRUCTION = ("다음 객관식 문제를 읽고 정답을 고르세요. 답은 보기의 알파벳 한 글자(A, B, C, D 중 하나)로만 쓰고, "
               "다른 설명은 쓰지 마세요.")
QUESTION_KEYS = ("id", "question", "options", "answer")
SHOWN_MESSAGE = 200              # characters of a failed answer's message shown; an endpoint may echo the request
RECORD_KEYS = ("id", "correct")
FULL_WIDTH = str.maketrans("ＡＢＣＤ①②③④", "ABCDABCD")
FENCED = re.compile(r"```(?:[A-Za-z]+\n)?(.*?)```", re.DOTALL)
ONLY = re.compile(r"^\W*([A-D])\W*$")
LABELLED = re.compile(r"(?:정답|답|answer)\s*(?:은|는|:|：|is)?\s*[:：]?\s*[\(\[]?\s*([A-D])(?![A-Za-z])", re.IGNORECASE)
STANDALONE = re.compile(r"(?<![A-Za-z])([A-D])(?![A-Za-z])")
NUMBER_ONLY = re.compile(r"^\W*([1-4])\W*(?:번)?\W*$")


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    options: tuple[str, ...]
    answer: str

    def prompt(self) -> str:
        options = "\n".join(f"{letter}. {option}" for letter, option in zip(LETTERS, self.options))
        return f"{INSTRUCTION}\n\n문제: {self.text}\n{options}\n\n정답:"


def load_questions(path: Path) -> list[Question]:
    """The questions of a JSON-lines file; an empty file or an id used twice is an error."""
    questions = [_question(path, number, item) for number, item in read_json_lines(path, QUESTION_KEYS)]
    if not questions:
        raise ValueError(f"{path}: holds no question")
    uses = Counter(question.id for question in questions)
    repeated = sorted(question_id for question_id, count in uses.items() if count > 1)
    if repeated:
        raise ValueError(f"{path}: question id(s) used more than once: {repeated}")
    return questions


def _question(path: Path, number: int, item: dict) -> Question:
    options = item["options"]
    if not isinstance(options, list) or len(options) != len(LETTERS) or item["answer"] not in LETTERS:
        raise ValueError(f"{path}:{number}: needs four options and an answer from {', '.join(LETTERS)}")
    return Question(str(item["id"]), str(item["question"]), tuple(str(option) for option in options), item["answer"])


def read_letter(text: str) -> str | None:
    """The chosen letter, or None when the answer does not name exactly one option.

    A fenced code block that holds only a letter is that letter; any other code block is not an answer, so a
    letter inside code is never read as the choice.
    """
    text = FENCED.sub(_fenced_letter, (text or "").translate(FULL_WIDTH)).strip()
    only = ONLY.match(text)
    if only:
        return only.group(1)
    labelled = LABELLED.findall(text)
    if labelled:
        return labelled[-1].upper()
    standalone = set(STANDALONE.findall(text))
    if len(standalone) == 1:
        return standalone.pop()
    number = NUMBER_ONLY.match(text)
    return LETTERS[int(number.group(1)) - 1] if number else None


def _fenced_letter(block: re.Match) -> str:
    return block.group(1) if ONLY.match(block.group(1)) else " "


@dataclass(frozen=True)
class Graded:
    question: str                   # the question's id; its text is never kept
    chosen: str | None
    correct: bool
    finish_reason: str | None = None
    output_tokens: int | None = None
    error: str | None = None

    def record(self) -> dict:
        return {"id": self.question, "chosen": self.chosen, "correct": self.correct}


@dataclass(frozen=True)
class Asking:
    base_url: str
    model: str
    temperature: float | None       # None sends none, so the profile's sampling applies
    max_tokens: int
    extra: dict                     # merged into each request, the technique switch included
    bearer_env: str | None = None

    def body(self, question: Question) -> dict:
        body = {"model": self.model, "messages": [{"role": "user", "content": question.prompt()}],
                "max_tokens": self.max_tokens}
        temperature = {} if self.temperature is None else {"temperature": self.temperature}
        return merged({**body, **temperature}, self.extra)

    def ask(self, question: Question) -> Graded:
        try:
            target = destination(self.base_url + COMPLETIONS_PATH, self.bearer_env)
            status, reply = request_json("POST", target, self.body(question))
        except (OSError, HTTPException) as problem:
            return Graded(question.id, None, False, error=str(problem)[:SHOWN_MESSAGE])
        if status != OK_STATUS:
            return Graded(question.id, None, False, error=f"HTTP {status}: {engine_message(reply)[:SHOWN_MESSAGE]}")
        incomplete = unfinished_choices(reply)
        if incomplete:
            return Graded(question.id, None, False, error=f"HTTP {status}: {incomplete}")
        choice = reply["choices"][0]
        chosen = read_letter((choice.get("message") or {}).get("content") or "")
        tokens = (reply.get("usage") or {}).get("completion_tokens")
        return Graded(question.id, chosen, chosen == question.answer, choice.get("finish_reason"), tokens)

    def all(self, questions: list[Question], concurrency: int) -> list[Graded]:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            graded = list(pool.map(self.ask, questions))
        for entry in graded:
            _show_error(entry)
        return graded


def _show_error(entry: Graded) -> None:
    """The question's id, and the status and at most the first characters of the message it failed with."""
    if entry.error:
        print(f"question {entry.question} failed: {entry.error}", file=sys.stderr)


def summary(graded: list[Graded], previous: dict[str, bool] | None = None) -> dict:
    answered = [entry for entry in graded if entry.error is None]
    correct = sum(entry.correct for entry in graded)
    report = {
        "questions": len(graded), "correct": correct, "accuracy": correct / len(graded) if graded else None,
        "unparseable": sum(1 for entry in answered if entry.chosen is None),
        "finished_at_length": sum(1 for entry in answered if entry.finish_reason == LENGTH_LIMIT),
        "errors": len(graded) - len(answered),
        "mean_output_tokens": mean([entry.output_tokens for entry in answered if entry.output_tokens is not None]),
    }
    if previous is not None:
        report["against"] = compare(previous, graded)
    return report


def load_records(path: Path) -> dict[str, bool]:
    """A previous run's `--out`: whether each question was answered right."""
    return {record["id"]: record["correct"] for _, record in read_json_lines(path, RECORD_KEYS)}


def compare(previous: dict[str, bool], graded: list[Graded]) -> dict:
    """The questions answered right in only one of two runs, and the exact two-sided McNemar p."""
    shared = [entry for entry in graded if entry.question in previous]
    only_before = sum(1 for entry in shared if previous[entry.question] and not entry.correct)
    only_now = sum(1 for entry in shared if entry.correct and not previous[entry.question])
    return {"questions_in_both": len(shared), "right_only_before": only_before, "right_only_now": only_now,
            "mcnemar_p": mcnemar_p(only_before, only_now)}


def mcnemar_p(only_before: int, only_now: int) -> float:
    """Exact two-sided: twice the binomial tail of the smaller count, n = b + c, probability 1/2, at most 1."""
    discordant = only_before + only_now
    tail = sum(math.comb(discordant, count) for count in range(min(only_before, only_now) + 1))
    return min(1.0, 2 * tail / 2 ** discordant)
