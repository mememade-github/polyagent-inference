"""The GGUF vocabulary reader, on a tiny file built here."""
import pytest

from polyagent_inference.models.vocabulary import read_gguf_tokens, read_vocabulary
from tiny_gguf import HAN_LEAD, HAN_MIDDLE, SPACE_HELLO, SPECIAL, write_gguf, write_gguf_without_tokens
from tiny_tokenizer import CLOSE, OPEN, write_tiktoken, write_tokenizer_json

TOKENS = ["a", SPACE_HELLO, HAN_MIDDLE, HAN_LEAD, SPECIAL]


@pytest.fixture
def byte_level(tmp_path):
    return write_gguf(tmp_path / "tiny.gguf", TOKENS)


def test_tokenizer_name_is_read(byte_level):
    assert read_gguf_tokens(byte_level)[0] == "gpt2"


def test_stored_pieces_are_read_in_order(byte_level):
    assert read_gguf_tokens(byte_level)[1] == [token.encode("utf-8") for token in TOKENS]


def test_byte_level_space_marker_becomes_a_space(byte_level):
    assert read_vocabulary(byte_level)[1] == b" hello"


def test_byte_level_piece_becomes_the_character_bytes(byte_level):
    assert read_vocabulary(byte_level)[2] == "中".encode("utf-8")


def test_byte_level_piece_can_end_inside_a_character(byte_level):
    assert read_vocabulary(byte_level)[3] == "中".encode("utf-8")[:2]


def test_special_token_is_kept_as_written(byte_level):
    assert read_vocabulary(byte_level)[4] == SPECIAL.encode("utf-8")


def test_other_tokenizer_pieces_are_kept_as_stored(tmp_path):
    path = write_gguf(tmp_path / "plain.gguf", [HAN_MIDDLE], tokenizer="llama")
    assert read_vocabulary(path) == [HAN_MIDDLE.encode("utf-8")]


def test_file_without_token_list_is_refused(tmp_path):
    with pytest.raises(ValueError, match="tokenizer.ggml.tokens"):
        read_vocabulary(write_gguf_without_tokens(tmp_path / "empty.gguf"))


def test_folder_without_tokenizer_files_is_refused(tmp_path):
    with pytest.raises(ValueError, match="expected GGUF, Basalt or a folder"):
        read_vocabulary(tmp_path)


# Checkpoint folders.

ZHONG_PIECE = HAN_MIDDLE


@pytest.fixture
def hugging_face(tmp_path):
    return write_tokenizer_json(tmp_path / "hf", ["a", SPACE_HELLO, ZHONG_PIECE], [OPEN, CLOSE])


def test_tokenizer_json_byte_level_piece_becomes_bytes(hugging_face):
    assert read_vocabulary(hugging_face)[2] == "中".encode("utf-8")


def test_tokenizer_json_added_tokens_keep_their_ids(hugging_face):
    assert read_vocabulary(hugging_face)[3:] == [OPEN.encode(), CLOSE.encode()]


def test_tokenizer_json_space_marker_becomes_a_space(hugging_face):
    assert read_vocabulary(hugging_face)[1] == b" hello"


def test_tokenizer_json_without_byte_level_keeps_pieces(tmp_path):
    folder = write_tokenizer_json(tmp_path / "plain", ["a", ZHONG_PIECE], [], decoder={"type": "Metaspace"})
    assert read_vocabulary(folder)[1] == ZHONG_PIECE.encode("utf-8")


def test_byte_level_inside_a_decoder_sequence_is_found(tmp_path):
    decoder = {"type": "Sequence", "decoders": [{"type": "Replace"}, {"type": "ByteLevel"}]}
    folder = write_tokenizer_json(tmp_path / "sequence", [ZHONG_PIECE], [], decoder=decoder)
    assert read_vocabulary(folder) == ["中".encode("utf-8")]


@pytest.fixture
def tiktoken(tmp_path):
    return write_tiktoken(tmp_path / "tiktoken", [b"!", "中".encode("utf-8"), "中".encode("utf-8")[:2]], {4: OPEN})


def test_tiktoken_ranks_are_the_token_ids(tiktoken):
    assert read_vocabulary(tiktoken)[:3] == [b"!", "中".encode("utf-8"), "中".encode("utf-8")[:2]]


def test_tiktoken_special_tokens_come_from_the_tokenizer_config(tiktoken):
    assert read_vocabulary(tiktoken)[4] == OPEN.encode()


def test_id_nobody_names_stands_for_no_bytes(tiktoken):
    assert read_vocabulary(tiktoken)[3] == b""


def test_tokenizer_json_is_preferred_over_tiktoken(tiktoken):
    write_tokenizer_json(tiktoken, ["x"], [])
    assert read_vocabulary(tiktoken) == [b"x"]
