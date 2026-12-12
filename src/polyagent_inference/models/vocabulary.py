"""Read a checkpoint's vocabulary as the bytes each token stands for.

Observed with a GGUF file whose `tokenizer.ggml.model` is `gpt2`: the token
list holds byte-level BPE pieces in their printable form (one printable
character per byte), not raw bytes. Read without decoding that form, no token
of a Chinese-capable model contained a Han character.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import BinaryIO, Iterator

SCALAR_FORMATS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
UINT32_TYPE = 4      # format version, value types
UINT64_TYPE = 10     # counts and lengths
STRING_TYPE = 8
ARRAY_TYPE = 9
MAGIC = b"GGUF"
TOKENS_KEY = "tokenizer.ggml.tokens"
TOKENIZER_KEY = "tokenizer.ggml.model"
BYTE_LEVEL_TOKENIZER = "gpt2"


def _scalar(file: BinaryIO, value_type: int):
    layout = SCALAR_FORMATS[value_type]
    data = file.read(struct.calcsize(layout))
    return struct.unpack(layout, data)[0]


def _count(file: BinaryIO) -> int:
    return _scalar(file, UINT64_TYPE)


def _string(file: BinaryIO) -> bytes:
    return file.read(_count(file))


def _array(file: BinaryIO) -> list[bytes] | None:
    """An array of strings, or None for an array of numbers (which this reader skips)."""
    element_type = _scalar(file, UINT32_TYPE)
    length = _count(file)
    if element_type == STRING_TYPE:
        return [_string(file) for _ in range(length)]
    file.seek(struct.calcsize(SCALAR_FORMATS[element_type]) * length, 1)
    return None


def _value(file: BinaryIO):
    value_type = _scalar(file, UINT32_TYPE)
    if value_type == STRING_TYPE:
        return _string(file)
    if value_type == ARRAY_TYPE:
        return _array(file)
    return _scalar(file, value_type)


def _metadata(file: BinaryIO) -> Iterator[tuple[str, object]]:
    """The key-value pairs of a GGUF header."""
    if file.read(len(MAGIC)) != MAGIC:
        raise ValueError("not a GGUF file")
    _scalar(file, UINT32_TYPE)               # format version
    _count(file)                   # tensor count
    for _ in range(_count(file)):
        yield _string(file).decode("utf-8"), _value(file)


def read_gguf_tokens(path: str | Path) -> tuple[str | None, list[bytes]]:
    """The tokenizer model name and the stored token pieces of a GGUF file."""
    with open(path, "rb") as file:
        wanted = {key: value for key, value in _metadata(file) if key in (TOKENS_KEY, TOKENIZER_KEY)}
    if TOKENS_KEY not in wanted:
        raise ValueError(f"{path} has no {TOKENS_KEY}")
    tokenizer = wanted.get(TOKENIZER_KEY)
    return (tokenizer.decode("utf-8") if tokenizer else None), wanted[TOKENS_KEY]


def _byte_level_table() -> dict[str, int]:
    """Printable character -> byte, as GPT-2 style byte-level BPE writes its pieces."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    shifted = [byte for byte in range(256) if byte not in printable]
    characters = [*printable, *(256 + index for index in range(len(shifted)))]
    return {chr(character): byte for character, byte in zip(characters, [*printable, *shifted])}


BYTE_LEVEL_TABLE = _byte_level_table()


def token_bytes(stored: bytes, tokenizer: str | None) -> bytes:
    """The bytes a stored piece stands for."""
    if tokenizer != BYTE_LEVEL_TOKENIZER:
        return stored
    text = stored.decode("utf-8", errors="replace")
    if not all(character in BYTE_LEVEL_TABLE for character in text):
        return stored                      # a special token, kept as written
    return bytes(BYTE_LEVEL_TABLE[character] for character in text)


def read_gguf_vocabulary(path: Path) -> list[bytes]:
    """Token id -> bytes, for a GGUF checkpoint."""
    tokenizer, stored = read_gguf_tokens(path)
    return [token_bytes(piece, tokenizer) for piece in stored]


def read_vocabulary(path: str | Path) -> list[bytes]:
    """Read a GGUF or Basalt file, or a folder with tokenizer files."""
    from .basalt import read_basalt_vocabulary
    from .tokenizers import FOLDER_READERS

    checkpoint = Path(path)
    if checkpoint.suffix == ".gguf":
        return read_gguf_vocabulary(checkpoint)
    if checkpoint.suffix == ".basalt":
        return read_basalt_vocabulary(checkpoint)
    reader = next((read for name, read in FOLDER_READERS if (checkpoint / name).is_file()), None)
    if reader is None:
        known = ", ".join(name for name, _ in FOLDER_READERS)
        raise ValueError(f"no vocabulary reader for {checkpoint.name}: expected GGUF, Basalt or a folder with {known}")
    return reader(checkpoint)
