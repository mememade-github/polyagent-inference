"""Vocabulary readers for checkpoint folders: a Hugging Face `tokenizer.json`, or a tiktoken rank file."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Callable, Mapping

from .vocabulary import BYTE_LEVEL_TABLE

TOKENIZER_JSON = "tokenizer.json"
TIKTOKEN_RANKS = "tiktoken.model"
TOKENIZER_CONFIG = "tokenizer_config.json"
BYTE_LEVEL = "ByteLevel"


def _component_types(component: object) -> set[str]:
    """The `type` of a tokenizer.json component and of every component it chains."""
    if not isinstance(component, dict):
        return set()
    nested = [*component.get("pretokenizers", ()), *component.get("decoders", ())]
    return {component.get("type"), *(kind for part in nested for kind in _component_types(part))}


def is_byte_level(tokenizer: Mapping[str, object]) -> bool:
    """Byte-level BPE writes each byte of a piece as one printable character."""
    kinds = _component_types(tokenizer.get("decoder")) | _component_types(tokenizer.get("pre_tokenizer"))
    return BYTE_LEVEL in kinds


def byte_level_bytes(piece: str) -> bytes:
    """The bytes a byte-level piece stands for; a piece outside that form is kept as written."""
    if not all(character in BYTE_LEVEL_TABLE for character in piece):
        return piece.encode("utf-8")
    return bytes(BYTE_LEVEL_TABLE[character] for character in piece)


def _as_list(by_id: Mapping[int, bytes]) -> list[bytes]:
    """Token id -> bytes as a list; an id nothing names stands for no bytes."""
    size = max(by_id, default=-1) + 1
    return [by_id.get(token_id, b"") for token_id in range(size)]


def read_tokenizer_json(folder: Path) -> list[bytes]:
    """The model vocabulary and the added tokens of a Hugging Face `tokenizer.json`."""
    tokenizer = json.loads((folder / TOKENIZER_JSON).read_text(encoding="utf-8"))
    decode = byte_level_bytes if is_byte_level(tokenizer) else (lambda piece: piece.encode("utf-8"))
    by_id = {token_id: decode(piece) for piece, token_id in tokenizer["model"]["vocab"].items()}
    by_id.update({added["id"]: added["content"].encode("utf-8") for added in tokenizer.get("added_tokens", ())})
    return _as_list(by_id)


def _rank_line(line: str) -> tuple[int, bytes]:
    encoded, rank = line.split()
    return int(rank), base64.b64decode(encoded)


def _added_tokens(folder: Path) -> dict[int, bytes]:
    """Special tokens that `tokenizer_config.json` names, by id."""
    path = folder / TOKENIZER_CONFIG
    if not path.is_file():
        return {}
    added = json.loads(path.read_text(encoding="utf-8")).get("added_tokens_decoder", {})
    return {int(token_id): entry["content"].encode("utf-8") for token_id, entry in added.items()}


def read_tiktoken(folder: Path) -> list[bytes]:
    """A tiktoken rank file (base64 bytes and rank per line) plus the special tokens of `tokenizer_config.json`."""
    lines = (folder / TIKTOKEN_RANKS).read_text(encoding="utf-8").splitlines()
    by_id = dict(_rank_line(line) for line in lines if line.strip())
    by_id.update(_added_tokens(folder))
    return _as_list(by_id)


# Checked in this order; the first file a folder holds chooses the reader.
FOLDER_READERS: tuple[tuple[str, Callable[[Path], list[bytes]]], ...] = (
    (TOKENIZER_JSON, read_tokenizer_json),
    (TIKTOKEN_RANKS, read_tiktoken),
)
