"""The llama.cpp adapter: one logit_bias field for masks and biases, one writer per field, declared releases only."""
import json

import pytest

from fake_engine import MODEL
from polyagent_inference.core.engine import ChatRequest, Unsupported
from polyagent_inference.core.primitives import ArtifactRef, Constraint, Phase, TokenBias, TokenMask
from polyagent_inference.core.technique import Guarantee
from polyagent_inference.engines.llamacpp.adapter import LlamaCpp

REQUEST = ChatRequest("m", ({"role": "user", "content": "hi"},))
MASKED_TOKEN = 5
OTHER_TOKEN = 9


@pytest.fixture
def engine():
    return LlamaCpp("b13043")


@pytest.fixture
def mask_lowering(engine, tmp_path):
    path = tmp_path / "mask.json"
    path.write_text(json.dumps([MASKED_TOKEN]), encoding="utf-8")
    mask = TokenMask((ArtifactRef("mask", str(path)),), Phase.ALL)
    return engine.resolve(mask, MODEL, Guarantee.HARD)


@pytest.fixture
def bias_lowering(engine):
    return engine.resolve(TokenBias(((MASKED_TOKEN, 3.0), (OTHER_TOKEN, -2.0))), MODEL, None)


def test_mask_entry_overrides_a_bias_given_before_it(engine, mask_lowering, bias_lowering):
    body = engine.build_request(REQUEST, [bias_lowering, mask_lowering])
    assert body["logit_bias"] == [[MASKED_TOKEN, False], [OTHER_TOKEN, -2.0]]


def test_mask_entry_overrides_a_bias_given_after_it(engine, mask_lowering, bias_lowering):
    body = engine.build_request(REQUEST, [mask_lowering, bias_lowering])
    assert body["logit_bias"] == [[MASKED_TOKEN, False], [OTHER_TOKEN, -2.0]]


def test_two_lowerings_writing_one_field_raise(engine):
    schema = engine.resolve(Constraint("json_schema", {"type": "object"}, Phase.ALL), MODEL, Guarantee.HARD)
    plain = engine.resolve(Constraint("json_object", None, Phase.ALL), MODEL, Guarantee.HARD)
    with pytest.raises(ValueError, match="response_format"):
        engine.build_request(REQUEST, [schema, plain])


def test_only_fields_the_adapter_wrote_are_sent(engine):
    assert set(engine.build_request(REQUEST, [])) == {"model", "messages", "stream"}


def test_numeric_bias_does_not_meet_a_hard_need(engine):
    assert isinstance(engine.resolve(TokenBias(((1, -100.0),)), MODEL, Guarantee.HARD), Unsupported)


def test_regular_expression_constraint_is_unsupported(engine):
    assert isinstance(engine.resolve(Constraint("regex", "x", Phase.ALL), MODEL, Guarantee.HARD), Unsupported)


def test_undeclared_release_is_refused():
    with pytest.raises(ValueError, match="no declarations for release 'b99999'"):
        LlamaCpp("b99999")
