"""Image parts of a message (ARCHITECTURE.md section 7).

An image arrives only inline, as a `data:` URL of a base64 PNG, JPEG or WebP: the engine never fetches an address a
caller supplies. The gateway checks that the payload is base64 (its letters and padding) but does not decode the
image; an engine that cannot read it refuses the request. `detail` is
accepted only as `auto` until a run shows an engine honour another value.
"""
from __future__ import annotations

import re

from .rejection import reject

IMAGE_PART = "image_url"
IMAGE_PART_KEYS = {"type", "image_url"}
IMAGE_URL_KEYS = {"url", "detail"}
DATA_URL_PREFIXES = tuple(f"data:image/{kind};base64," for kind in ("png", "jpeg", "webp"))
REMOTE_PREFIXES = ("http://", "https://")
DETAILS = ("auto",)
BASE64 = re.compile(r"(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?")


def is_image(part: object) -> bool:
    return isinstance(part, dict) and part.get("type") == IMAGE_PART


def checked_image_part(where: str, part: dict) -> dict:
    """The part as the engine gets it: unchanged."""
    image = part.get("image_url")
    if set(part) != IMAGE_PART_KEYS or not isinstance(image, dict) or set(image) - IMAGE_URL_KEYS:
        raise reject(where, 'must be {"type": "image_url", "image_url": {"url": ..., "detail"?: "auto"}}')
    _check_url(f"{where}.image_url.url", image.get("url"))
    if image.get("detail", DETAILS[0]) not in DETAILS:
        raise reject(f"{where}.image_url.detail", "only auto is accepted: no run has shown an engine honour another")
    return part


def _check_url(where: str, url: object) -> None:
    if isinstance(url, str) and url.startswith(REMOTE_PREFIXES):
        raise reject(where, "remote addresses are not fetched; send the image as a data: URL")
    if not isinstance(url, str) or not url.startswith(DATA_URL_PREFIXES):
        raise reject(where, "must be a data: URL of a base64 PNG, JPEG or WebP image")
    payload = url.partition(",")[2]
    if not payload or not BASE64.fullmatch(payload):
        raise reject(where, "the data after base64, is not base64: letters, digits, + and /, padded with = to a "
                            "multiple of 4")
