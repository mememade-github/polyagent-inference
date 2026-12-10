"""Solid-colour PNG images as `data:` URLs, written with the standard library: the image probes and `measure` send
them (ARCHITECTURE.md section 12)."""
from __future__ import annotations

import base64
import struct
import zlib

SIGNATURE = b"\x89PNG\r\n\x1a\n"
BIT_DEPTH = 8
RGB = 2                    # the PNG colour type of 8-bit red, green, blue samples
NO_FILTER = b"\x00"        # the filter byte that starts every row
DATA_URL_PREFIX = "data:image/png;base64,"


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def solid_png(width: int, height: int, colour: tuple[int, int, int]) -> bytes:
    """One colour throughout; compressed row by row, so a large image needs little memory."""
    header = struct.pack(">IIBBBBB", width, height, BIT_DEPTH, RGB, 0, 0, 0)
    row = NO_FILTER + bytes(colour) * width
    compressor = zlib.compressobj()
    pixels = b"".join(compressor.compress(row) for _ in range(height)) + compressor.flush()
    return SIGNATURE + _chunk(b"IHDR", header) + _chunk(b"IDAT", pixels) + _chunk(b"IEND", b"")


def png_data_url(width: int, height: int, colour: tuple[int, int, int]) -> str:
    return DATA_URL_PREFIX + base64.b64encode(solid_png(width, height, colour)).decode("ascii")


def image_part(url: str) -> dict:
    """The content part of a chat message that carries the image at `url`."""
    return {"type": "image_url", "image_url": {"url": url}}
