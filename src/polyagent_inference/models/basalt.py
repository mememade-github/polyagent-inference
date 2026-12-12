"""The embedded Qwen4 tokenizer in a Basalt v2 pack (v0.7.3 tools/model_file.py, serve/server.py)."""
from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import BinaryIO

from .tokenizers import byte_level_bytes

HEADER_SIZE = 64 << 10
HEADER = struct.Struct("<8sIIQ40x")
ENTRY = struct.Struct("<64sQQ32s16x")
MAX_ENTRIES = (HEADER_SIZE - HEADER.size) // ENTRY.size
MAX_TOKENIZER_SECTION = 64 << 20   # bound a single JSON read even if an entry points into the weights
REGULAR, CONTROL = 1, 3


def _directory(file: BinaryIO) -> dict[bytes, tuple[int, int, bytes]]:
    header = file.read(HEADER_SIZE)
    if len(header) != HEADER_SIZE:
        raise ValueError("truncated Basalt header")
    magic, version, count, length = HEADER.unpack_from(header)
    if magic != b"BASALTMF" or version != 2 or count > MAX_ENTRIES:
        raise ValueError("expected a Basalt v2 pack")
    if length > os.fstat(file.fileno()).st_size:
        raise ValueError("truncated Basalt pack")
    sections = {}
    for index in range(count):
        name, offset, size, digest = ENTRY.unpack_from(header, HEADER.size + index * ENTRY.size)
        key = name.rstrip(b"\0")
        if key in sections or offset < HEADER_SIZE or offset + size > length:
            raise ValueError(f"invalid Basalt section {key!r}")
        sections[key] = (offset, size, digest)
    return sections


def _section(file: BinaryIO, sections, name: bytes):
    key = b"tokenizer/" + name
    if key not in sections:
        raise ValueError(f"missing Basalt section {key!r}")
    offset, size, digest = sections[key]
    if size > MAX_TOKENIZER_SECTION:
        raise ValueError(f"oversized Basalt section {key!r}")
    file.seek(offset)
    raw = file.read(size)
    if len(raw) != size or hashlib.sha256(raw).digest() != digest:
        raise ValueError(f"Basalt section {key!r} failed SHA-256 verification")
    return json.loads(raw)


def _tokens(vocabulary: dict, types: list) -> list[bytes]:
    by_id = [b""] * len(vocabulary)
    for piece, index in vocabulary.items():
        if type(index) is not int or not 0 <= index < len(by_id) or by_id[index] or not piece:
            raise ValueError("invalid or duplicate Basalt token id")
        kind = types[index]
        if type(kind) is not int or kind not in (REGULAR, CONTROL):
            raise ValueError(f"unsupported Basalt token type {kind!r}")
        by_id[index] = byte_level_bytes(piece) if kind == REGULAR else piece.encode("utf-8")
    return by_id


def read_basalt_vocabulary(path: Path) -> list[bytes]:
    with path.open("rb") as file:
        sections = _directory(file)
        config = _section(file, sections, b"tokenizer.json")
        vocabulary = _section(file, sections, b"vocab.json")
        types = _section(file, sections, b"token_type.json")
    if not isinstance(config, dict) or config.get("model") != "gpt2" or config.get("pre") != "qwen4":
        raise ValueError("expected a Basalt Qwen4 byte-level tokenizer")
    if not isinstance(vocabulary, dict) or not vocabulary or not isinstance(types, list) or not (
            len(types) == len(vocabulary) == config.get("vocab_size")):
        raise ValueError("inconsistent Basalt vocabulary and token types")
    return _tokens(vocabulary, types)
