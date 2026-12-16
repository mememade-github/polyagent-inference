"""Probes of image input against an engine (ARCHITECTURE.md section 12). Run colour and pixel probes for image
profiles. Only vLLM enforces the profile's image count in the engine as well as the gateway.

- `image_colours`: two images of one solid colour each, red and blue; each answer names its colour as a word and
  not the other colour;
- `image_count_limit`: one image more than the profile's per-prompt limit is refused for that reason;
- `image_pixel_cap`: an image with four times the profile's pixel cap is served, and its prompt holds as many tokens
  as the capped image takes: the text alone, plus one token per 1,024 pixels of the cap, plus 2, less at most one
  row of tokens. That relation is as observed on the vLLM build with Qwen4 (ARCHITECTURE.md section 13, D28), not
  documented; an engine that ignores the image fails;
- `image_refused`: a text-only launch refuses one image for that reason.

The refusal reasons are the vLLM build's messages (round 12).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Mapping

from ..http import destination, OK_STATUS, request_json
from ..png import image_part, png_data_url
from .probe import CHAT_PATH, PROBE_TIMEOUT_SECONDS, ProbeError, ProbeResult, ProbeTarget, refused_for, shown

ANSWER_TOKENS = 16
SIDE = 256
COLOURS = {"red": (220, 20, 20), "blue": (20, 40, 220)}
GREEN = (20, 160, 60)
COLOUR_PROMPT = "What colour is this image? Answer with one word."
PATCH_SIDE = 32
PIXELS_PER_TOKEN = PATCH_SIDE * PATCH_SIDE      # 32 x 32 pixels per image token (D28)
IMAGE_MARKER_TOKENS = 2         # the tokens that open and close an image in the prompt (D28)
OVER_CAP = 4
COUNT_REFUSAL = "At most {} image(s) may be provided"
WORD = re.compile(r"[a-z]+")


def capped_tokens(max_pixels: int) -> int:
    """The most prompt tokens one image takes under the pixel cap, by the relation observed in D28."""
    return math.ceil(max_pixels / PIXELS_PER_TOKEN) + IMAGE_MARKER_TOKENS


def row_tokens(max_pixels: int) -> int:
    """The tokens of one row across a square image at the cap: what a side rounded down one step would lose."""
    return math.isqrt(max_pixels) // PATCH_SIDE


def names_only(text: str, colour: str) -> bool:
    """The answer names `colour` as a word and no other probe colour."""
    words = set(WORD.findall(text.lower()))
    return colour in words and not (set(COLOURS) - {colour}) & words


@dataclass(frozen=True)
class ImageProbes:
    """The probes, for an engine that serves its model under `model`; `extra` goes into every request (for example
    reasoning off, so the answer comes within a few tokens)."""

    model: str | None
    extra: Mapping[str, object] = field(default_factory=dict)

    def _ask(self, target: ProbeTarget, urls: list[str]) -> tuple[int, object]:
        content = [*map(image_part, urls), {"type": "text", "text": COLOUR_PROMPT}]
        body = {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": ANSWER_TOKENS,
                **({"model": self.model} if self.model else {}), **self.extra}
        url = destination(target.base_url + CHAT_PATH, target.bearer_env)
        return request_json("POST", url, body, timeout=PROBE_TIMEOUT_SECONDS)

    def _answer(self, target: ProbeTarget, urls: list[str]) -> dict:
        status, answer = self._ask(target, urls)
        if status != OK_STATUS or not isinstance(answer, dict):
            raise ProbeError(f"POST {CHAT_PATH} answered HTTP {status}: {shown(str(answer))}")
        return answer

    def _said(self, target: ProbeTarget, colour: tuple[int, int, int]) -> str:
        message = self._answer(target, [png_data_url(SIDE, SIDE, colour)])["choices"][0]["message"]
        return message.get("content") or ""

    def image_colours(self, target: ProbeTarget) -> ProbeResult:
        said = {name: self._said(target, colour) for name, colour in COLOURS.items()}
        passed = all(names_only(text, name) for name, text in said.items())
        return ProbeResult("image_colours", passed, "; ".join(f"{name}: {shown(text)}" for name, text in said.items()))

    def image_count_limit(self, target: ProbeTarget) -> ProbeResult:
        count = target.images.per_prompt + 1
        status, answer = self._ask(target, [png_data_url(SIDE, SIDE, COLOURS["red"])] * count)
        observation = f"{count} images: HTTP {status} {shown(str(answer))}"
        passed = refused_for(status, answer, COUNT_REFUSAL.format(target.images.per_prompt))
        return ProbeResult("image_count_limit", passed, observation)

    def image_pixel_cap(self, target: ProbeTarget) -> ProbeResult:
        cap = target.images.max_pixels
        side = math.isqrt(OVER_CAP * cap)
        text = self._prompt_tokens(target, [])
        large = self._prompt_tokens(target, [png_data_url(side, side, GREEN)])
        bound = text + capped_tokens(cap)
        least = bound - row_tokens(cap)
        observation = (f"{side}x{side} image: {large} prompt tokens; text alone {text}; "
                       f"bounds {least} to {bound} for cap {cap}")
        return ProbeResult("image_pixel_cap", least <= large <= bound, observation)

    def _prompt_tokens(self, target: ProbeTarget, urls: list[str]) -> int:
        return int(self._answer(target, urls)["usage"]["prompt_tokens"])

    def image_refused(self, target: ProbeTarget) -> ProbeResult:
        status, answer = self._ask(target, [png_data_url(SIDE, SIDE, COLOURS["red"])])
        observation = f"text-only launch, one image: HTTP {status} {shown(str(answer))}"
        return ProbeResult("image_refused", refused_for(status, answer, COUNT_REFUSAL.format(0)), observation)
