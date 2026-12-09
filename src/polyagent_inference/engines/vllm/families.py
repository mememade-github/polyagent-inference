"""Names and launch settings that exist only inside vLLM, per model family (ARCHITECTURE.md section 3).

A release module declares its family table from these rows.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class Family:
    reasoning_parser: str | None = None                                  # `--reasoning-parser` value
    launch: Mapping[str, object] = field(default_factory=dict)           # settings every launch of the family needs
    kv_cache: Mapping[str, object] = field(default_factory=dict)         # settings a cache precision change needs


def qwen4() -> Family:
    """The Qwen4 series: remote tokenizer code, text only, its own reasoning parser, an FP8 indexer cache."""
    return Family("qwen4", {"--trust-remote-code": True, "--language-model-only": True},
                  {"--attention-config.indexer_kv_dtype": "fp8"})
