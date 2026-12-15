"""Keep letters of unwanted scripts out of the output.

Only letters are judged (Unicode general category L), each after compatibility normalization (NFKC), so `ℓ`, `ª`,
`ʰ` and full-width Latin count as Latin, and the micro and ohm signs as Greek. `forbid` bans the letters of the
named scripts (by the code point blocks below); `allow` bans every letter whose normalized form has a letter whose
Unicode name lacks all of the allowed names as a word. Names are read case-insensitively. Python's own Unicode
database decides, so a character newer than that database is unassigned there and never banned.

A token is banned when it holds a banned letter, or when it ends in an incomplete UTF-8 sequence that a banned
letter can complete and no permitted letter can. So no token that holds a banned letter can be emitted, and every
permitted letter stays spellable; a banned letter can still be spelled byte by byte through a lead byte it shares
with a permitted letter (kana and the Hangul compatibility jamo share one), and the output check counts what gets
through. `tail_rule` closes that path where a plugin follows the pending tail (vLLM): while a tail that both kinds
of letter can complete is pending, the same rule judges the tail and the next token together. Combining marks, digits, punctuation, symbols, emoji (with variation selectors and keycaps) and white space
are never banned as tokens and never counted; those that share a lead byte only with banned letters cannot be
spelled. On the Qwen4 vocabulary that is 825 characters in `allow` mode (`hangul`, `latin`, `greek`): 541 digits,
signs and punctuation of the Indic, Thai, Lao and Tibetan scripts under lead byte e0 (U+0816 to U+0FDA), 217 of
Arabic, Hebrew and Syriac, and the 64 hexagram symbols U+4DC0 to U+4DFF; in `forbid` mode (`han`, `hiragana`,
`katakana`) only the 64 hexagram symbols.
"""
from __future__ import annotations

import codecs
import sys
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

from ...core.primitives import Constraint, OutputCheck, Phase, Scope, TokenMask
from ...core.technique import Domain, Guarantee, Preparation, Realization, Technique, register
from ...launch.store import TAILS_FOLDER

# Code point ranges by script name for `forbid`. These are block ranges, not the Unicode Script property; only the
# letters in them are banned.
SCRIPTS: dict[str, tuple[tuple[int, int], ...]] = {
    "han": ((0x2E80, 0x2FDF), (0x3005, 0x3007), (0x3021, 0x3029), (0x3038, 0x303B), (0x3400, 0x4DBF),
            (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x323AF)),
    "hiragana": ((0x3041, 0x309F),),
    "katakana": ((0x30A1, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F)),
    "cyrillic": ((0x0400, 0x052F), (0x1C80, 0x1C8F), (0x2DE0, 0x2DFF), (0xA640, 0xA69F)),
    "hangul": ((0x1100, 0x11FF), (0x3131, 0x318E), (0xA960, 0xA97F), (0xAC00, 0xD7A3), (0xD7B0, 0xD7FF)),
}
# Names `allow` accepts: scripts whose letters carry the name as a word of their Unicode name.
ALLOWABLE = ("hangul", "latin", "greek")
LETTER = "L"                     # first letter of the letters' general categories
LAST_CODE_POINT = sys.maxunicode
MASK_RULE = 4                    # part of a mask file's key: a mask built under another rule is not reused
Ranges = tuple[tuple[int, int], ...]


def ranges_of(scripts: tuple[str, ...]) -> Ranges:
    return merged(code_range for name in scripts for code_range in SCRIPTS[name.lower()])


def merged(ranges) -> Ranges:
    """Ranges sorted and joined where they touch or overlap, as `in_ranges` and `overlaps` need them."""
    result: list[tuple[int, int]] = []
    for code_range in sorted(ranges):
        _add_range(result, code_range)
    return tuple(result)


def _add_range(result: list[tuple[int, int]], code_range: tuple[int, int]) -> None:
    """Append a range, or widen the last one when the new range touches or overlaps it."""
    low, high = code_range
    if result and low <= result[-1][1] + 1:
        result[-1] = (result[-1][0], max(result[-1][1], high))
        return
    result.append(code_range)


def in_ranges(code_point: int, ranges: Ranges) -> bool:
    index = bisect_right(ranges, (code_point, LAST_CODE_POINT)) - 1
    return index >= 0 and ranges[index][1] >= code_point


def overlaps(low: int, high: int, ranges: Ranges) -> bool:
    """Whether some code point from `low` to `high` lies in `ranges`."""
    index = max(bisect_right(ranges, (low, LAST_CODE_POINT)) - 1, 0)
    return any(range_low <= high and low <= range_high for range_low, range_high in ranges[index:index + 2])


def count_in(text: str, ranges: Ranges) -> int:
    return sum(1 for character in text if in_ranges(ord(character), ranges))


@dataclass(frozen=True)
class Letters:
    """The letters script_guard bans and the letters it permits, as merged code point ranges."""

    banned: Ranges
    permitted: Ranges


@lru_cache(maxsize=8)
def guarded_letters(forbid: tuple[str, ...] = (), allow: tuple[str, ...] = ()) -> Letters:
    """Every letter, sorted into banned and permitted by the one list given."""
    is_banned = _forbidden(ranges_of(forbid)) if forbid else _outside({name.upper() for name in allow})
    letters = [chr(code_point) for code_point in range(LAST_CODE_POINT + 1)
               if unicodedata.category(chr(code_point))[0] == LETTER]
    verdicts = [(ord(letter), is_banned(normalized_letters(letter))) for letter in letters]
    return Letters(merged((point, point) for point, ban in verdicts if ban),
                   merged((point, point) for point, ban in verdicts if not ban))


def normalized_letters(letter: str) -> str:
    """The letters of the character's NFKC form; the character itself when that form has none."""
    form = "".join(part for part in unicodedata.normalize("NFKC", letter) if unicodedata.category(part)[0] == LETTER)
    return form or letter


def _forbidden(ranges: Ranges) -> Callable[[str], bool]:
    return lambda letters: any(in_ranges(ord(letter), ranges) for letter in letters)


def _outside(words: set[str]) -> Callable[[str], bool]:
    return lambda letters: any(not words & set(unicodedata.name(letter, "").split()) for letter in letters)


@dataclass(frozen=True)
class LeadByte:
    """What a UTF-8 lead byte says about the character it starts."""

    length: int          # bytes in the whole character
    payload_mask: int    # the bits of the lead byte that belong to the code point
    lowest: int          # the smallest code point UTF-8 writes with this many bytes


# Lowest lead byte of each character length, longest first.
LEAD_BYTES = ((0xF0, LeadByte(4, 0x07, 0x10000)), (0xE0, LeadByte(3, 0x0F, 0x800)), (0xC2, LeadByte(2, 0x1F, 0x80)))
CONTINUATION_MASK = 0xC0
CONTINUATION_MARK = 0x80
CONTINUATION_PAYLOAD = 0x3F
CONTINUATION_BITS = 6
CONTINUATION_BYTES = range(CONTINUATION_MARK, CONTINUATION_MARK + CONTINUATION_PAYLOAD + 1)
BYTE_VALUES = 256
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


def completions(tail: bytes) -> tuple[int, int]:
    """The lowest and highest code point a character that starts with `tail` can have. An overlong start, which no
    character completes, gives an empty range (lowest above highest)."""
    lead = lead_of(tail[0])
    known = tail[0] & lead.payload_mask
    for byte in tail[1:]:
        known = (known << CONTINUATION_BITS) | (byte & CONTINUATION_PAYLOAD)
    missing_bits = CONTINUATION_BITS * (lead.length - len(tail))
    low = known << missing_bits
    return max(low, lead.lowest), low | ((1 << missing_bits) - 1)


def banned(token: bytes, letters: Letters) -> bool:
    """A token is banned when it holds a banned letter, or ends in a sequence only a banned letter can complete."""
    return _bans(token.decode("utf-8", errors="ignore"), unfinished_tail(token), letters)


def banned_after(tail: bytes, token: bytes, letters: Letters) -> bool:
    """The same rule for a token that follows a pending tail, judged on what the two write together."""
    return _bans(*decoded_after(tail, token), letters)


def _bans(text: str, tail: bytes, letters: Letters) -> bool:
    return bool(count_in(text, letters.banned)) or _only_banned_complete(tail, letters)


def _only_banned_complete(tail: bytes, letters: Letters) -> bool:
    """Whether a banned letter, and no permitted one, can complete the tail."""
    if not tail:
        return False
    low, high = completions(tail)
    if low > high:
        return False                     # an overlong start: no character completes it
    return overlaps(low, high, letters.banned) and not overlaps(low, high, letters.permitted)


def decoded_after(tail: bytes, token: bytes) -> tuple[str, bytes]:
    """What a UTF-8 decoder writes when `token` follows the pending `tail`, and the tail it then holds. A byte that
    cannot continue the sequence ends it as U+FFFD, which is no letter."""
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    decoder.decode(tail)
    text = decoder.decode(token)
    pending, _ = decoder.getstate()
    return text, pending


def shared_tails(letters: Letters) -> list[bytes]:
    """Every tail a decoder can hold that both a banned and a permitted letter can complete; a tail comes after its
    prefixes. Only after such a tail can a permitted token go on to a banned letter."""
    found: list[bytes] = []
    candidates = [bytes([lead]) for lead in range(LEAD_BYTES[-1][0], BYTE_VALUES)]
    while candidates:
        shared = [tail for tail in candidates if decoded_after(b"", tail)[1] == tail and _shared(tail, letters)]
        found += shared
        candidates = [tail + bytes([byte]) for tail in shared for byte in CONTINUATION_BYTES]
    return found


def _shared(tail: bytes, letters: Letters) -> bool:
    low, high = completions(tail)
    return overlaps(low, high, letters.banned) and overlaps(low, high, letters.permitted)


def tail_rule(vocabulary: list[bytes], letters: Letters) -> dict[str, dict[str, list[int]]]:
    """What the vLLM plugin needs to follow a pending tail, with byte strings in hex: per shared tail the tokens banned
    while it is pending (`tails`), the tokens that leave it pending by themselves (`ends`), and the tokens of
    continuation bytes only, which extend the tail before them (`continuations`)."""
    tails = shared_tails(letters)
    following = [token_id for token_id, token in enumerate(vocabulary) if token[:1] and is_continuation(token[0])]
    return {
        "tails": {tail.hex(): [token_id for token_id in following if banned_after(tail, vocabulary[token_id], letters)]
                  for tail in tails},
        "ends": _grouped(vocabulary, lambda token: _own_tail(token, tails)),
        "continuations": _grouped(vocabulary, lambda token: token if _continues(token) else None),
    }


def _own_tail(token: bytes, tails: list[bytes]) -> bytes | None:
    """The shared tail a token with a non-continuation byte leaves pending, whatever came before it."""
    tail = decoded_after(b"", token)[1]
    return tail if tail in tails and not _continues(token) else None


def _continues(token: bytes) -> bool:
    """A token of continuation bytes only (or of none), which extends the pending tail instead of replacing it."""
    return all(is_continuation(byte) for byte in token)


def _grouped(vocabulary: list[bytes], key: Callable[[bytes], bytes | None]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for token_id, token in enumerate(vocabulary):
        value = key(token)
        if value is not None:
            groups.setdefault(value.hex(), []).append(token_id)
    return groups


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

    def interchangeable(self, first, other) -> bool:
        # Both are generated from the same Letters. The release must also cover the same unit.
        return {type(first), type(other)} == {TokenMask, Constraint}

    @dataclass(frozen=True)
    class Params:
        forbid: tuple[str, ...] = ()
        allow: tuple[str, ...] = ()
        phase: str = "all"

        def __post_init__(self) -> None:
            object.__setattr__(self, "forbid", _lower_case(self.forbid))     # names are read case-insensitively
            object.__setattr__(self, "allow", _lower_case(self.allow))
            if bool(self.forbid) == bool(self.allow):
                raise ValueError("give exactly one of forbid and allow")
            _check_names("forbid", self.forbid, SCRIPTS)
            _check_names("allow", self.allow, ALLOWABLE)
            Phase(self.phase)

        def mode(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
            """The one list given, as the output check's parameters."""
            return (("forbid", self.forbid),) if self.forbid else (("allow", self.allow),)

    def requires(self, params) -> frozenset:
        return frozenset()

    def realizations(self, model, params, preparation: Preparation):
        """Prefer a mask. On engines without masks both modes use the format slot."""
        phase = Phase(params.phase)
        count = OutputCheck("script_count", params.mode())
        letters = guarded_letters(params.forbid, params.allow)
        options = []
        if preparation.declares(TokenMask):
            mask = self._mask(preparation, params, letters)
            options.append(Realization("token_mask", (TokenMask((mask,), phase), count), Guarantee.HARD))
        if not options or params.forbid:
            grammar = Constraint("grammar", gbnf_outside(letters.banned), phase, "gbnf")
            options.append(Realization("grammar", (grammar, count), Guarantee.HARD))
        return options

    def _mask(self, preparation: Preparation, params, letters: Letters):
        store, checkpoint = preparation.store, preparation.checkpoint

        def build():
            vocabulary = store.vocabulary(checkpoint)
            return [token_id for token_id, token in enumerate(vocabulary) if banned(token, letters)]

        key = {"rule": MASK_RULE, **{name: sorted(names) for name, names in params.mode()}}
        mask = store.derived(self.name, key, checkpoint, build)
        store.companion(mask, TAILS_FOLDER, lambda: tail_rule(store.vocabulary(checkpoint), letters))
        return mask


def _lower_case(names) -> tuple[str, ...]:
    return tuple(str(name).lower() for name in names)


def _check_names(field: str, names: tuple[str, ...], known) -> None:
    unknown = [name for name in names if name not in known]
    if unknown:
        raise ValueError(f"{field} must name scripts from {sorted(known)}; got {list(names)}")
