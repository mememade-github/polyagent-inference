"""Process techniques and reasoning_policy: parameters and model requirements."""
import ast
from pathlib import Path

import pytest

from polyagent_inference.core.primitives import Reasoning, ReasoningBudget
from polyagent_inference.core.technique import Preparation, registry
from polyagent_inference.models.spec import Trait
from polyagent_inference.techniques.quality.reasoning_policy import ReasoningPolicy
from polyagent_inference.techniques.speed.speculative_decoding import MAX_DRAFT_TOKENS, SpeculativeDecoding
from thinker import ARTIFACT, THINKER, thinker_store


def test_mtp_needs_a_prediction_head():
    assert SpeculativeDecoding().requires(SpeculativeDecoding.Params("mtp")) == frozenset({Trait.MTP_HEAD})


def test_unknown_speculative_method_is_refused():
    with pytest.raises(ValueError, match="method must be one of"):
        SpeculativeDecoding.Params("dflash")


def test_draft_length_must_be_positive():
    with pytest.raises(ValueError, match="from 1 to 8"):
        SpeculativeDecoding.Params("mtp", 0)


def test_draft_length_is_bounded():
    with pytest.raises(ValueError, match="from 1 to 8"):
        SpeculativeDecoding.Params("mtp", 9)


def test_reasoning_policy_needs_reasoning_markers():
    assert ReasoningPolicy().requires(ReasoningPolicy.Params("low")) == frozenset({Trait.REASONING_MARKERS})


def test_reasoning_policy_needs_an_effort():
    with pytest.raises(ValueError, match="effort must be a non-empty string"):
        ReasoningPolicy.Params("")


@pytest.fixture
def preparation(tmp_path):
    return Preparation(ARTIFACT, thinker_store(tmp_path), lambda primitive: primitive in (Reasoning, ReasoningBudget))


def test_reasoning_policy_sets_the_effort(preparation):
    realization = ReasoningPolicy().realizations(THINKER, ReasoningPolicy.Params("none"), preparation)[0]
    assert realization.primitives == (Reasoning((("effort", "none"),)),)


def test_reasoning_policy_takes_a_budget_alone(preparation):
    realization = ReasoningPolicy().realizations(THINKER, ReasoningPolicy.Params(budget=256), preparation)[0]
    assert realization.primitives == (ReasoningBudget(256),)


def test_reasoning_policy_needs_an_effort_or_a_budget():
    with pytest.raises(ValueError, match="give effort, budget or both"):
        ReasoningPolicy.Params()


def test_reasoning_budget_is_a_positive_whole_number():
    with pytest.raises(ValueError, match="at least 1"):
        ReasoningPolicy.Params(budget=0)


def test_a_budget_with_reasoning_off_is_refused():
    with pytest.raises(ValueError, match="no use with effort 'none'"):
        ReasoningPolicy.Params("none", 256)


def test_reasoning_off_also_closes_the_budget_slot():
    assert Reasoning((("effort", "none"),)).claims() == frozenset({"reasoning.effort", "reasoning.budget"})


def test_ngram_needs_no_model_trait():
    assert SpeculativeDecoding().requires(SpeculativeDecoding.Params("ngram", 4)) == frozenset()


def test_lookup_window_belongs_to_ngram():
    with pytest.raises(ValueError, match="belong to method 'ngram'"):
        SpeculativeDecoding.Params("mtp", 1, lookup_min=5)


def test_lookup_window_must_be_ordered():
    with pytest.raises(ValueError, match="must not exceed"):
        SpeculativeDecoding.Params("ngram", 4, lookup_min=6, lookup_max=5)


def test_reasoning_effort_occupies_its_slot():
    assert Reasoning((("effort", "low"),)).slots() == frozenset({"reasoning.effort"})


def test_draft_bound_is_the_plugin_scan_bound():
    source = Path(__file__).parents[1] / "plugins" / "vllm" / "src" / "polyagent_vllm" / "arguments.py"
    constants = {node.targets[0].id: node.value for node in ast.parse(source.read_text()).body
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    assert ast.literal_eval(constants["MAX_DRAFT_TOKENS"]) == MAX_DRAFT_TOKENS


def test_prefix_cache_is_no_technique():
    assert "prefix_cache" not in registry()
