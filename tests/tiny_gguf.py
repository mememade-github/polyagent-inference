"""Write a minimal GGUF file: a header with metadata and no tensors."""
from __future__ import annotations

import struct
from pathlib import Path

GGUF_VERSION = 3
UINT32 = 4
INT32 = 5
STRING = 8
ARRAY = 9

# Byte-level BPE writes each byte as one printable character; these are pieces in that form.
HAN_MIDDLE = "ä¸Ń"          # the bytes e4 b8 ad: the character 中
HAN_LEAD = "ä¸"             # the bytes e4 b8: the start of 中, unfinished
SPACE_HELLO = "Ġhello"       # the bytes of " hello"
SPECIAL = "<|im_end|>"


def _string(text: str) -> bytes:
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _string_value(text: str) -> bytes:
    return struct.pack("<I", STRING) + _string(text)


def _string_array(items: list[str]) -> bytes:
    return struct.pack("<IIQ", ARRAY, STRING, len(items)) + b"".join(_string(item) for item in items)


def _number_array(numbers: list[int]) -> bytes:
    return struct.pack("<IIQ", ARRAY, INT32, len(numbers)) + b"".join(struct.pack("<i", number) for number in numbers)


def _metadata(tokenizer: str, token_count: int) -> list[tuple[str, bytes]]:
    """A scalar, a string and a number array, which a reader must step over."""
    return [("general.alignment", struct.pack("<II", UINT32, 32)),
            ("tokenizer.ggml.model", _string_value(tokenizer)),
            ("tokenizer.ggml.token_type", _number_array([1] * token_count))]


def _write(path: Path, entries: list[tuple[str, bytes]]) -> Path:
    header = b"GGUF" + struct.pack("<IQQ", GGUF_VERSION, 0, len(entries))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + b"".join(_string(key) + value for key, value in entries))
    return path


def write_gguf(path: Path, tokens: list[str], tokenizer: str = "gpt2") -> Path:
    return _write(path, [*_metadata(tokenizer, len(tokens)), ("tokenizer.ggml.tokens", _string_array(tokens))])


def write_gguf_without_tokens(path: Path) -> Path:
    return _write(path, _metadata("gpt2", 0))
