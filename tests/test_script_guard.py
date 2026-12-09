"""script_guard: which tokens it bans, and the grammar it writes."""
from polyagent_inference.techniques.quality.script_guard import banned, gbnf_outside, ranges_of, unfinished_tail

HAN = ranges_of(("Han",))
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
    assert banned("привет".encode("utf-8"), ranges_of(("Cyrillic",)))


def test_grammar_excludes_each_range_with_eight_digit_escapes():
    assert gbnf_outside(((0x4E00, 0x9FFF), (0x20000, 0x323AF))) == \
        "root ::= [^\\U00004E00-\\U00009FFF\\U00020000-\\U000323AF]*"
