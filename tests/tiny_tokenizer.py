"""Write minimal tokenizer files of a checkpoint folder: a Hugging Face `tokenizer.json`, or tiktoken ranks."""
from __future__ import annotations

import base64
import json
from pathlib import Path

BYTE_LEVEL_DECODER = {"type": "ByteLevel", "add_prefix_space": False}
OPEN, CLOSE = "<think>", "</think>"


def write_tokenizer_json(folder: Path, pieces: list[str], added: list[str], decoder: dict | None = None) -> Path:
    """`pieces` get ids from 0; `added` tokens follow them."""
    folder.mkdir(parents=True, exist_ok=True)
    tokenizer = {"model": {"type": "BPE", "vocab": {piece: index for index, piece in enumerate(pieces)}},
                 "added_tokens": [{"id": len(pieces) + index, "content": content}
                                  for index, content in enumerate(added)],
                 "decoder": decoder if decoder is not None else BYTE_LEVEL_DECODER}
    (folder / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    return folder


def write_tiktoken(folder: Path, tokens: list[bytes], specials: dict[int, str]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    lines = [f"{base64.b64encode(token).decode('ascii')} {rank}" for rank, token in enumerate(tokens)]
    (folder / "tiktoken.model").write_text("\n".join(lines) + "\n", encoding="utf-8")
    decoder = {str(token_id): {"content": content, "special": True} for token_id, content in specials.items()}
    (folder / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": decoder}), encoding="utf-8")
    return folder
