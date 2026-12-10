"""Names and launch settings that exist only inside vLLM, per model family (ARCHITECTURE.md section 3).

A release module declares its family table from these rows.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class Family:
    reasoning_parser: str | None = None                                  # `--reasoning-parser` value
    tool_call_parser: str | None = None                                  # `--tool-call-parser` value
    launch: Mapping[str, object] = field(default_factory=dict)           # settings every launch of the family needs
    kv_cache: Mapping[str, object] = field(default_factory=dict)         # settings a cache precision change needs
    modalities: tuple[str, ...] = ()                                     # inputs besides text its checkpoints take
    text_only: Mapping[str, object] = field(default_factory=dict)        # settings of a launch without image input


def qwen4() -> Family:
    """The Qwen4 series: remote tokenizer code, image and video besides text, its own reasoning and tool-call parsers,
    an FP8 indexer cache. A launch without image input loads the language model only."""
    return Family(reasoning_parser="qwen4", tool_call_parser="qwen4", launch={"--trust-remote-code": True},
                  kv_cache={"--attention-config.indexer_kv_dtype": "fp8"}, modalities=("image", "video"),
                  text_only={"--language-model-only": True})
