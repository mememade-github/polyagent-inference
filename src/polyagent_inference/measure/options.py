"""The options of `measure` and `evaluate`, defined once: argparse reads them, and a helper receives them again."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


def concurrency_levels(text: str) -> tuple[int, ...]:
    levels = tuple(int(part) for part in text.split(","))
    if min(levels) < 1:
        raise argparse.ArgumentTypeError("each concurrency level is at least 1")
    return levels


def json_object(text: str) -> dict:
    value = json.loads(text)
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("a JSON object is needed")
    return value


# Fields neither command reads the answers of: a stream of tool-call deltas carries no text to time or grade.
TOOL_FIELDS = ("tools", "tool_choice")


def request_fields(text: str) -> dict:
    """A JSON object of request fields with at most one choice and no tools: both commands read one text answer per
    request."""
    fields = json_object(text)
    choices = fields.get("n", 1)
    if type(choices) is not int or choices != 1:
        raise argparse.ArgumentTypeError(f"n {json.dumps(choices)} is refused: measure and evaluate count and grade "
                                         "one choice per request, so n must be 1")
    tools = [name for name in TOOL_FIELDS if name in fields]
    if tools:
        raise argparse.ArgumentTypeError(f"{tools[0]} is refused: measure and evaluate time and grade text answers, "
                                         "and a tool call carries none")
    return fields


@dataclass(frozen=True)
class ImageSize:
    width: int
    height: int

    def __str__(self) -> str:
        return f"{self.width}x{self.height}"


def image_size(text: str) -> ImageSize:
    """`WIDTHxHEIGHT`, each a whole number of at least 1."""
    parts = text.split("x")
    if len(parts) != 2 or not all(part.isdigit() and int(part) >= 1 for part in parts):
        raise argparse.ArgumentTypeError("an image size is WIDTHxHEIGHT, for example 1024x1024")
    return ImageSize(int(parts[0]), int(parts[1]))


@dataclass(frozen=True)
class Option:
    flag: str
    settings: Mapping[str, object]          # keyword arguments of `add_argument`

    def add_to(self, command: argparse.ArgumentParser) -> None:
        command.add_argument(self.flag, **self.settings)

    def dest(self) -> str:
        return self.flag.removeprefix("--").replace("-", "_")

    def forwarded(self, value: object) -> list[str]:
        """The option as command-line text again; an unset value or an unset switch is left out."""
        if value is None or value is False:
            return []
        if value is True:
            return [self.flag]
        return [self.flag, _text(value)]


def _text(value: object) -> str:
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, tuple):
        return ",".join(str(item) for item in value)
    return json.dumps(value) if isinstance(value, dict) else str(value)


TARGET = (
    Option("--url", {"required": True, "help": "base URL of the gateway or the engine"}),
    Option("--direct-engine", {"action": "store_true", "help": "use the profile's engine credentials at --url"}),
    Option("--model", {"help": "model name (default: the first that GET /v1/models lists)"}),
    Option("--extra", {"type": request_fields, "default": {},
                       "help": "JSON object merged into each request; n, if given, must be 1; no tools"}),
    Option("--without", {"metavar": "TECHNIQUE", "help": "switch this technique off in each request"}),
    Option("--out", {"type": Path, "help": "also write the result to this file"}),
)
MEASURE = (
    *TARGET,
    Option("--concurrency", {"type": concurrency_levels, "default": (1,),
                             "help": "comma-separated concurrency levels, run one after another (default: 1)"}),
    Option("--requests", {"type": int, "default": 24, "help": "requests per level (default: %(default)s)"}),
    Option("--no-warmup", {"action": "store_true",
                           "help": "measure from the first request; by default one wave at the highest level runs "
                                   "first and is reported apart as `warmup`"}),
    Option("--max-tokens", {"type": int, "default": 512, "help": "(default: %(default)s)"}),
    Option("--prompts", {"type": Path, "help": "JSON list of prompt texts (default: the bundled Korean set)"}),
    Option("--image", {"type": image_size, "metavar": "WIDTHxHEIGHT",
                       "help": "attach a generated solid-colour PNG of this size, of a new colour, to each request "
                               "(default: none)"}),
    Option("--slo-ttft-p99", {"type": float, "metavar": "SECONDS", "help": "objective on time to first token"}),
    Option("--slo-tpot-p99", {"type": float, "metavar": "SECONDS", "help": "objective on time per output token"}),
)
EVALUATE = (
    *TARGET,
    Option("--questions", {"type": Path, "required": True,
                           "help": "JSON lines: id, question, options (four), answer (A to D)"}),
    Option("--concurrency", {"type": int, "default": 8, "help": "(default: %(default)s)"}),
    Option("--temperature", {"type": float, "default": 0.0, "help": "(default: %(default)s)"}),
    Option("--no-temperature", {"action": "store_true",
                                "help": "send no temperature, so the profile's sampling applies"}),
    Option("--max-tokens", {"type": int, "default": 4096,
                            "help": "room for reasoning and the letter (default: %(default)s)"}),
    Option("--against", {"type": Path, "help": "an earlier --out, for the paired comparison"}),
)


def add_options(command: argparse.ArgumentParser, options: Sequence[Option]) -> argparse.ArgumentParser:
    for option in options:
        option.add_to(command)
    return command


def forwarded(arguments: argparse.Namespace, options: Sequence[Option]) -> list[str]:
    return [text for option in options for text in option.forwarded(getattr(arguments, option.dest()))]
