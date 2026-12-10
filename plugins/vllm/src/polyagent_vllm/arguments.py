"""What a request asks of the processor, and the files it names. Standard library only."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

DIRECTORY_VARIABLE = "POLYAGENT_MASK_DIR"
MARKERS_FILE = "markers.json"
TAILS_FOLDER = "tails"                                    # a mask's tail rule: tails/<mask id>.json
ALL_KEY = "polyagent_mask_all"
ANSWER_KEY = "polyagent_mask_answer"
MASK_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
RESERVED_IDS = frozenset({Path(MARKERS_FILE).stem})      # file stems in the directory that are not masks
# Draft tokens per step this processor follows; the gateway's speculative_decoding technique has the same bound.
MAX_DRAFT_TOKENS = 8
SCAN_WINDOW = MAX_DRAFT_TOKENS + 1                        # committed tokens scanned per step: one, plus the drafts


@dataclass(frozen=True)
class MaskRequest:
    """Mask file ids to apply in each phase."""

    all: tuple[str, ...] = ()
    answer: tuple[str, ...] = ()

    def is_empty(self) -> bool:
        return not self.all and not self.answer


@dataclass(frozen=True)
class Markers:
    """Token ids of the reasoning-open and reasoning-close markers."""

    open: int
    close: int


def _ids_of(extra: Mapping[str, object], key: str) -> tuple[str, ...]:
    value = extra.get(key, [])
    if not isinstance(value, list) or not all(_is_mask_id(item) for item in value):
        raise ValueError(f"{key} must be a list of mask ids (letters, digits, '_', '.', '-'; "
                         f"not {sorted(RESERVED_IDS)})")
    return tuple(value)


def _is_mask_id(item: object) -> bool:
    return isinstance(item, str) and MASK_ID.fullmatch(item) is not None and item not in RESERVED_IDS


def requested(extra_args: Mapping[str, object] | None) -> MaskRequest:
    """The masks a request names, checked for form only."""
    extra = extra_args or {}
    return MaskRequest(_ids_of(extra, ALL_KEY), _ids_of(extra, ANSWER_KEY))


def mask_directory() -> Path:
    configured = os.environ.get(DIRECTORY_VARIABLE)
    if not configured:
        raise ValueError(f"{DIRECTORY_VARIABLE} is not set in the engine's environment")
    return Path(configured)


def validated(extra_args: Mapping[str, object] | None, directory: Path) -> MaskRequest:
    """The request's masks, each with a file, and the marker file when the answer phase is asked for."""
    request = requested(extra_args)
    missing = [mask_id for mask_id in (*request.all, *request.answer) if not (directory / f"{mask_id}.json").is_file()]
    if missing:
        raise ValueError(f"no mask file for id(s) {missing}")
    if request.answer and not (directory / MARKERS_FILE).is_file():
        raise ValueError(f"{ANSWER_KEY} needs the reasoning markers, and {MARKERS_FILE} is missing")
    return request


def draft_tokens(vllm_config) -> int:
    """Draft tokens per step the engine was started with; 0 without speculative decoding."""
    speculative = getattr(vllm_config, "speculative_config", None)
    return getattr(speculative, "num_speculative_tokens", None) or 0


def read_ids(directory: Path, mask_id: str) -> list[int]:
    return [int(token) for token in json.loads((directory / f"{mask_id}.json").read_text(encoding="utf-8"))]


def read_tails(directory: Path, mask_id: str) -> dict:
    """The mask's tail rule (`tails`, `ends`, `continuations`), or nothing for a mask without one."""
    path = directory / TAILS_FOLDER / f"{mask_id}.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_markers(directory: Path) -> Markers | None:
    path = directory / MARKERS_FILE
    if not path.is_file():
        return None
    markers = json.loads(path.read_text(encoding="utf-8"))
    return Markers(int(markers["open"]), int(markers["close"]))
