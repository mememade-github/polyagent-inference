"""script_guard: which tokens it bans, and the grammar it writes."""
import pytest

from polyagent_inference.api.ops import script_count
from polyagent_inference.core.primitives import TokenMask
from polyagent_inference.core.technique import Preparation
from polyagent_inference.techniques.quality.script_guard import (ScriptGuard, banned, banned_after, gbnf_outside,
                                                                 guarded_letters, shared_tails, tail_rule,
                                                                 unfinished_tail)
from thinker import ARTIFACT, THINKER, thinker_store

HAN = guarded_letters(forbid=("Han",))
ZHONG = "中".encode("utf-8")       # e4 b8 ad
HAN_WORD = "中文".encode("utf-8")


def test_token_with_whole_han_characters_is_banned():
    assert banned(HAN_WORD, HAN)


def test_token_with_han_after_latin_is_banned():
    assert banned(b"ab" + ZHONG, HAN)


def test_token_ending_in_an_unfinished_han_character_is_banned():
    assert banned(b"ab" + ZHONG[:2], HAN)


def test_token_that_is_only_a_han_lead_byte_is_banned():
    assert banned(ZHONG[:1], HAN)


def test_continuation_only_fragment_is_not_banned():
    assert not banned(ZHONG[1:], HAN)


def test_unfinished_tail_of_a_finished_character_is_empty():
    assert unfinished_tail(b"x" + ZHONG) == b""


def test_unfinished_tail_is_the_started_character():
    assert unfinished_tail(b"x" + ZHONG[:2]) == ZHONG[:2]


def test_latin_token_is_not_banned():
    assert not banned(b" hello", HAN)


def test_cyrillic_token_is_left_alone():
    assert not banned("привет".encode("utf-8"), HAN)


def test_hangul_token_is_left_alone():
    assert not banned("한국".encode("utf-8"), HAN)


def test_unfinished_hangul_character_is_left_alone():
    assert not banned("한".encode("utf-8")[:2], HAN)


def test_unfinished_cyrillic_character_is_left_alone():
    assert not banned("п".encode("utf-8")[:1], HAN)


def test_forbidding_cyrillic_bans_a_cyrillic_token():
    assert banned("привет".encode("utf-8"), guarded_letters(forbid=("Cyrillic",)))


def test_grammar_excludes_each_range_with_eight_digit_escapes():
    assert gbnf_outside(((0x4E00, 0x9FFF), (0x20000, 0x323AF))) == \
        "root ::= [^\\U00004E00-\\U00009FFF\\U00020000-\\U000323AF]*"


# allow: letters outside the allowed scripts are banned; nothing else is.

ALLOWED = guarded_letters(allow=("hangul", "latin", "greek"))
GA = "가".encode("utf-8")           # ea b0 80
GWE = "궤".encode("utf-8")          # ea b6 a4: the vocabulary below has no "ea b6" token


@pytest.mark.parametrize("token", [
    "中".encode("utf-8"),            # a letter of a script not in the list
    "あ".encode("utf-8"),
    "ｱ".encode("utf-8"),             # half-width katakana: katakana after normalization
    ZHONG[:2],                       # an unfinished sequence only banned letters can complete
])
def test_allow_bans(token):
    assert banned(token, ALLOWED)


@pytest.mark.parametrize("token", [
    b" hello", GA, "é".encode("utf-8"), "ａ".encode("utf-8"),     # allowed letters, full-width Latin included
    "ℓªʰ".encode("utf-8"), "µΩ".encode("utf-8"),                  # Latin and Greek after normalization
    "ㄱ".encode("utf-8"), "\u0301".encode("utf-8"),               # a compatibility jamo; a combining mark
    "😀".encode("utf-8"), "1\ufe0f\u20e3".encode("utf-8"),        # an emoji; a keycap with its variation selector
    b"7", b"!", " ".encode("utf-8"),                                # a digit, punctuation, white space
    GA[:2],                                                         # an unfinished sequence only Hangul can finish
])
def test_allow_keeps(token):
    assert not banned(token, ALLOWED)


def test_a_lead_byte_shared_with_banned_letters_stays_open_for_a_permitted_one():
    """The old tail rule banned the lone lead byte `ea`, which Yi syllables share, and so made 궤 unspellable."""
    vocabulary = [GWE[:1], GWE[1:], "中".encode("utf-8")]
    open_tokens = [token for token in vocabulary if not banned(token, ALLOWED)]
    assert b"".join(open_tokens) == GWE


def test_forbid_leaves_the_lead_byte_kana_shares_with_hangul_jamo():
    assert not banned("ㄱ".encode("utf-8")[:1], guarded_letters(forbid=("Han", "Hiragana", "Katakana")))


def test_allow_count_is_the_letters_outside_the_list():
    assert script_count({"allow": ("hangul", "latin", "greek")}, "가a中😀7あ.µΩ\u0301")["count"] == 2


def test_allow_and_forbid_are_exclusive():
    with pytest.raises(ValueError, match="exactly one of forbid and allow"):
        ScriptGuard.Params(forbid=("Han",), allow=("hangul",))


@pytest.mark.parametrize("name", ["korean", "katakana"])
def test_allow_names_hangul_latin_or_greek(name):
    with pytest.raises(ValueError, match="allow must name scripts"):
        ScriptGuard.Params(allow=(name,))


def test_allow_mask_is_the_only_realization(tmp_path):
    params = ScriptGuard.Params(allow=("hangul", "latin", "greek"), phase="answer")
    preparation = Preparation(ARTIFACT, thinker_store(tmp_path), lambda primitive: primitive is TokenMask)
    realizations = ScriptGuard().realizations(THINKER, params, preparation)
    assert [realization.name for realization in realizations] == ["token_mask"]


def test_a_lone_lead_byte_whose_three_byte_characters_are_all_banned_is_banned():
    """`e0` starts only U+0800 to U+0FFF, where Hangul, Latin and Greek have no letter."""
    assert banned(b"\xe0", ALLOWED)


def test_a_lone_four_byte_lead_stays_open_for_letters_above_u10000():
    """`f0` starts U+10000 to U+3FFFF, which holds permitted letters such as MATHEMATICAL BOLD CAPITAL A (Latin)."""
    assert not banned(b"\xf0", ALLOWED)


def test_an_overlong_start_is_left_open():
    assert not banned(b"\xe0\x80", ALLOWED)


# After a pending tail: the same rule, judged on the tail and the next token together.

KANA = guarded_letters(forbid=("han", "hiragana", "katakana"))
A_KATAKANA = "ア".encode("utf-8")   # e3 82 a2
GIYEOK = "ㄱ".encode("utf-8")       # e3 84 b1: a compatibility jamo, under the lead byte kana use too


@pytest.mark.parametrize("letters", [KANA, ALLOWED])
def test_a_continuation_into_a_tail_only_kana_finish_is_banned(letters):
    assert banned_after(A_KATAKANA[:1], A_KATAKANA[1:2], letters)


def test_a_continuation_that_finishes_a_banned_letter_is_banned():
    assert banned_after(A_KATAKANA[:2], A_KATAKANA[2:], KANA)


@pytest.mark.parametrize("letters", [KANA, ALLOWED])
def test_a_jamo_stays_spellable_byte_by_byte(letters):
    assert not (banned_after(GIYEOK[:1], GIYEOK[1:2], letters) or banned_after(GIYEOK[:2], GIYEOK[2:], letters))


def test_a_token_that_breaks_the_sequence_is_judged_by_what_it_writes():
    assert not banned_after(A_KATAKANA[:1], b" a", KANA)


def test_shared_tails_are_those_both_kinds_of_letter_can_finish():
    assert {tail.hex() for tail in shared_tails(KANA)} == {"e3", "e380", "ef", "efbd", "efbe", "f0"}


def test_the_tail_rule_lists_bans_per_tail_and_the_tokens_it_follows():
    vocabulary = [A_KATAKANA[:1], A_KATAKANA[1:2], A_KATAKANA[2:], GIYEOK[1:2], b"a" + A_KATAKANA[:1],
                  A_KATAKANA[1:], b"x"]
    rule = tail_rule(vocabulary, KANA)
    assert (rule["tails"]["e3"], rule["ends"], rule["continuations"]) == (
        [1, 2, 5], {"e3": [0, 4]}, {"82": [1], "a2": [2], "84": [3], "82a2": [5]})     # e3 a2 starts only Han


def test_script_names_are_read_case_insensitively():
    assert ScriptGuard.Params(forbid=("Han",), allow=()).forbid == ("han",)
