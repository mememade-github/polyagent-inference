"""What both measurements need from the endpoint they call."""
from __future__ import annotations

import json
from pathlib import Path

from ..http import destination, get_object

MODELS_PATH = "/v1/models"
MODELS_TIMEOUT_SECONDS = 60
SWITCH_FIELD = "polyagent"
LENGTH_LIMIT = "length"          # the finish reason of an answer cut at max_tokens
ERROR_CHARACTERS = 300           # how much of a failed answer's body a report keeps


def first_model(base_url: str, bearer_env: str | None = None) -> str:
    """The first model the endpoint lists: the profile's name on the gateway, the served name on an engine."""
    listing = get_object(destination(base_url + MODELS_PATH, bearer_env), MODELS_TIMEOUT_SECONDS)
    if not listing or not listing.get("data"):
        raise RuntimeError(f"{base_url}{MODELS_PATH} lists no model; give --model")
    return listing["data"][0]["id"]


def merged(base: dict, extra: dict) -> dict:
    """`base` with `extra` merged in; nested objects are merged key by key, any other value replaces."""
    result = dict(base)
    for key, value in extra.items():
        both_objects = isinstance(value, dict) and isinstance(result.get(key), dict)
        result[key] = merged(result[key], value) if both_objects else value
    return result


def request_extra(extra: dict, without: str | None) -> dict:
    """What each request carries besides its own fields: `extra`, and the switch that turns `without` off."""
    return merged(extra, {SWITCH_FIELD: {"techniques": {without: False}}}) if without else extra


def read_json_lines(path: Path, required: tuple[str, ...]) -> list[tuple[int, dict]]:
    """The objects of a JSON-lines file with their line numbers. A malformed line or a missing key is an error that
    names the line."""
    lines = enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
    return [(number, _record(path, number, line, required)) for number, line in lines if line.strip()]


def _record(path: Path, number: int, line: str, required: tuple[str, ...]) -> dict:
    try:
        record = json.loads(line)
    except ValueError as problem:
        raise ValueError(f"{path}:{number}: not a JSON object: {problem}") from problem
    if not isinstance(record, dict):
        raise ValueError(f"{path}:{number}: not a JSON object")
    missing = [key for key in required if key not in record]
    if missing:
        raise ValueError(f"{path}:{number}: missing {missing}")
    return record
