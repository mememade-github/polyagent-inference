"""What a profile bounds besides the engine's own limits: images and choices in one request, and requests with images
in flight at once (ARCHITECTURE.md section 7)."""
from __future__ import annotations

import threading
from contextlib import ExitStack
from typing import Mapping, Sequence

from ..core.plan import Plan, RequestRejected
from ..core.primitives import Choices
from ..core.request import CallerField
from .images import is_image
from .rejection import reject

CODE = "unsupported_field"


def check_bounds(messages: Sequence[Mapping[str, object]], caller: Sequence[CallerField], plan: Plan) -> int:
    """Return the number of images for the in-flight reservation."""
    images = [(i, j, part["image_url"]) for i, message in enumerate(messages)
              if isinstance(message.get("content"), list)
              for j, part in enumerate(message["content"]) if is_image(part)]
    _check_images(len(images), plan)
    for i, j, image in images:
        _check_detail(image, plan.image_input.details, f"messages[{i}].content[{j}].image_url.detail")
    _check_choices(caller, plan.profile.serving["parallel"])
    return len(images)


def _check_detail(image: dict, modes: tuple[str, ...], where: str) -> None:
    if "detail" in image and image["detail"] not in modes:
        raise reject(where, f"unsupported image detail for this profile (accepted: {', '.join(modes)})")


def _check_images(count: int, plan: Plan) -> None:
    """At most the profile's images per prompt; none when the profile is text-only."""
    accepted = plan.image_input
    if count and accepted is None:
        raise RequestRejected(CODE, ["image parts are not accepted: this profile is text-only"], "messages")
    if accepted is not None and count > accepted.per_prompt:
        reason = f"{count} images in one request; this profile accepts at most {accepted.per_prompt}"
        raise RequestRejected(CODE, [reason], "messages")


class ImagesInFlight(Exception):
    """Every place for a request with images is taken."""

    def __init__(self, limit: int):
        super().__init__(f"{limit} requests with images are in flight, this profile's limit (serving.images.in_flight); "
                         "retry when one has finished")


class ImageSlots:
    """The requests with images one profile has in flight. The engine encodes images one after another; without this
    bound a stream of large images queued without end and the engine's memory grew with the queue (ARCHITECTURE.md
    section 13, D35)."""

    def __init__(self, limit: int):
        self._limit = limit
        self._free = threading.BoundedSemaphore(limit)

    def take(self, images: int) -> ExitStack:
        """A place, held until the returned stack closes; a request without images holds none."""
        held = ExitStack()
        if not images:
            return held
        if not self._free.acquire(blocking=False):
            raise ImagesInFlight(self._limit)
        held.callback(self._free.release)
        return held


def _check_choices(caller: Sequence[CallerField], parallel: int) -> None:
    """No more answers than the sequences the engine runs at once."""
    counts = [field.primitive.count for field in caller if isinstance(field.primitive, Choices)]
    if counts and counts[0] > parallel:
        raise RequestRejected(CODE, [f"n: at most {parallel}, the profile's parallel sequences"], "n")
