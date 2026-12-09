"""Keep characters of unwanted scripts out of the output."""
from __future__ import annotations

from dataclasses import dataclass

from ...core.primitives import Constraint, OutputCheck, Phase, Scope, TokenMask
from ...core.technique import Domain, Guarantee, Realization, Technique, register

# Code point ranges by script name. These are block ranges, not the Unicode Script property.
SCRIPTS: dict[str, tuple[tuple[int, int], ...]] = {
    "Han": ((0x2E80, 0x2FDF), (0x3005, 0x3007), (0x3021, 0x3029), (0x3038, 0x303B), (0x3400, 0x4DBF),
            (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x323AF)),
    "Hiragana": ((0x3041, 0x309F),),
    "Katakana": ((0x30A1, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F)),
    "Cyrillic": ((0x0400, 0x052F), (0x1C80, 0x1C8F), (0x2DE0, 0x2DFF), (0xA640, 0xA69F)),
    "Hangul": ((0x1100, 0x11FF), (0x3131, 0x318E), (0xA960, 0xA97F), (0xAC00, 0xD7A3), (0xD7B0, 0xD7FF)),
}


def ranges_of(scripts: tuple[str, ...]) -> tuple[tuple[int, int], ...]:
    return tuple(code_range for name in scripts for code_range in SCRIPTS[name])


def in_ranges(code_point: int, ranges) -> bool:
    return any(low <= code_point <= high for low, high in ranges)


def count_in(text: str, ranges) -> int:
    return sum(1 for character in text if in_ranges(ord(character), ranges))


@dataclass(frozen=True)
class LeadByte:
    """What a UTF-8 lead byte says about the character it starts."""

    length: int          # bytes in the whole character
    payload_mask: int    # the bits of the lead byte that belong to the code point


# Lowest lead byte of each character length, longest first.
LEAD_BYTES = ((0xF0, LeadByte(4, 0x07)), (0xE0, LeadByte(3, 0x0F)), (0xC2, LeadByte(2, 0x1F)))
CONTINUATION_MASK = 0xC0
CONTINUATION_MARK = 0x80
CONTINUATION_PAYLOAD = 0x3F
CONTINUATION_BITS = 6
LONGEST_CHARACTER = 4


def lead_of(byte: int) -> LeadByte | None:
    """The character a byte starts, or None for an ASCII, continuation or invalid byte."""
    return next((lead for lowest, lead in LEAD_BYTES if byte >= lowest), None)


def is_continuation(byte: int) -> bool:
    return byte & CONTINUATION_MASK == CONTINUATION_MARK


def unfinished_tail(token: bytes) -> bytes:
    """The bytes of a multi-byte character that the token starts at its end but does not finish."""
    window = range(len(token) - 1, max(len(token) - LONGEST_CHARACTER, -1), -1)
    start = next((position for position in window if not is_continuation(token[position])), None)
    if start is None:
        return b""
    lead = lead_of(token[start])
    if lead is None or lead.length <= len(token) - start:
        return b""
    return token[start:]


def reachable(tail: bytes, ranges) -> bool:
    """Whether some character that starts with `tail` lies in `ranges`."""
    lead = lead_of(tail[0])
    known = tail[0] & lead.payload_mask
    for byte in tail[1:]:
        known = (known << CONTINUATION_BITS) | (byte & CONTINUATION_PAYLOAD)
    missing_bits = CONTINUATION_BITS * (lead.length - len(tail))
    low = known << missing_bits
    high = low | ((1 << missing_bits) - 1)
    return any(low <= range_high and range_low <= high for range_low, range_high in ranges)


def banned(token: bytes, ranges) -> bool:
    """A token is banned when it holds a forbidden character or starts one at its end.

    A model with a byte-level vocabulary can assemble a character from several
    tokens. Banning every token that starts a forbidden character without
    finishing it closes that path; it also bans the start of any other
    character that shares those leading bytes.
    """
    if count_in(token.decode("utf-8", errors="ignore"), ranges):
        return True
    tail = unfinished_tail(token)
    return bool(tail) and reachable(tail, ranges)


def gbnf_escape(code_point: int) -> str:
    """A code point as a GBNF escape. The eight-digit form holds every code point."""
    return f"\\U{code_point:08X}"


def gbnf_outside(ranges) -> str:
    """A GBNF grammar that accepts any text without a character in `ranges`."""
    return "root ::= [^" + "".join(f"{gbnf_escape(low)}-{gbnf_escape(high)}" for low, high in ranges) + "]*"


@register
class ScriptGuard(Technique):
    name = "script_guard"
    domain = Domain.QUALITY
    scope = Scope.REQUEST

    @dataclass(frozen=True)
    class Params:
        forbid: tuple[str, ...]
        phase: str = "all"

        def __post_init__(self) -> None:
            object.__setattr__(self, "forbid", tuple(self.forbid))
            unknown = [name for name in self.forbid if name not in SCRIPTS]
            if not self.forbid or unknown:
                raise ValueError(f"forbid must name scripts from {sorted(SCRIPTS)}; got {list(self.forbid)}")
            Phase(self.phase)

    def requires(self, params) -> frozenset:
        return frozenset()                    # it needs only the vocabulary

    def prepare(self, model, checkpoint, params, store):
        ranges = ranges_of(params.forbid)

        def build():
            vocabulary = store.vocabulary(checkpoint)
            return [token_id for token_id, token in enumerate(vocabulary) if banned(token, ranges)]

        return {"mask": store.derived(self.name, sorted(params.forbid), checkpoint, build)}

    def realizations(self, model, params, prepared):
        phase = Phase(params.phase)
        ranges = ranges_of(params.forbid)
        count = OutputCheck("script_count", (("forbid", params.forbid),))
        return [
            Realization("token_mask", (TokenMask((prepared["mask"],), phase), count), Guarantee.HARD),
            Realization("grammar", (Constraint("grammar", gbnf_outside(ranges), phase, "gbnf"), count),
                        Guarantee.HARD),
        ]
