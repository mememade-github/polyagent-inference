"""Planning rules of ARCHITECTURE.md section 4.6 that the llama.cpp adapter cannot exercise, on a fake engine."""
import pytest

from fake_engine import (FakeEngine, MODEL, catalogue, constraint_capability, grammar, mask, profile,
                         regex, technique)
from polyagent_inference.core.engine import Unsupported
from polyagent_inference.core.plan import Rejected
from polyagent_inference.core.planner import Planner
from polyagent_inference.core.primitives import Sampling, TokenBias
from polyagent_inference.core.technique import Guarantee, Policy, Realization

HARD = Guarantee.HARD
JSON_NEEDS_A = constraint_capability("json_schema", "json", {"mode": "a"})
GRAMMAR_NEEDS_B = constraint_capability("grammar", "grammar", {"mode": "b"})


def plan_of(engine, *techniques, entries):
    return Planner(engine, None, catalogue(*techniques)).plan(profile(*entries), MODEL)


def rejection_of(engine, *techniques, entries) -> Rejected:
    with pytest.raises(Rejected) as caught:
        plan_of(engine, *techniques, entries=entries)
    return caught.value


# Step 9: the first candidate of each technique, then the caller fields, then the fallbacks.

FALLBACK_GUARD = technique("guard", [Realization("mask", (mask(),), HARD),
                                     Realization("grammar", (grammar(),), HARD)])
FIRST_GUARD = technique("guard", [Realization("grammar", (grammar(),), HARD)])


@pytest.fixture
def setting_conflict_plan():
    return plan_of(FakeEngine([JSON_NEEDS_A, GRAMMAR_NEEDS_B]), FALLBACK_GUARD, entries=[{"use": "guard"}])


def test_caller_field_keeps_its_setting_against_a_fallback(setting_conflict_plan):
    assert [candidate.realization.name for candidate in setting_conflict_plan.menu["guard"]] == ["mask"]


def test_dropped_fallback_names_the_setting(setting_conflict_plan):
    assert "guard grammar: launch setting conflict: mode is fixed to 'a', needs 'b'" in setting_conflict_plan.drops


def test_first_candidate_keeps_its_setting_against_a_caller_field():
    plan = plan_of(FakeEngine([JSON_NEEDS_A, GRAMMAR_NEEDS_B]), FIRST_GUARD, entries=[{"use": "guard"}])
    assert isinstance(plan.caller_fields["response_format"], Unsupported)


def test_a_mechanism_of_a_kind_the_request_schema_refuses_is_not_a_caller_field():
    plan = plan_of(FakeEngine([JSON_NEEDS_A, GRAMMAR_NEEDS_B]), FALLBACK_GUARD, entries=[])
    assert [accepted.via for accepted in plan.caller_fields["response_format"]] == ["json"]


def test_caller_field_mechanism_dropped_by_a_first_candidate_is_reported():
    plan = plan_of(FakeEngine([JSON_NEEDS_A, GRAMMAR_NEEDS_B]), FIRST_GUARD, entries=[{"use": "guard"}])
    assert "field response_format via json: launch setting conflict: mode is fixed to 'b', needs 'a'" in plan.drops


def test_first_choice_conflict_preserves_the_fallback_and_its_reason():
    competing = technique("competing", [Realization("regex", (regex(),), HARD),
                                        Realization("mask", (mask(),), HARD)])
    regex_a = constraint_capability("regex", "regex", {"mode": "a"})
    plan = plan_of(FakeEngine([GRAMMAR_NEEDS_B, regex_a]), FIRST_GUARD, competing,
                   entries=[{"use": "guard"}, {"use": "competing"}])
    menu = {name: [choice.realization.name for choice in choices] for name, choices in plan.menu.items()}
    assert (menu, plan.drops) == (
        {"guard": ["grammar"], "competing": ["mask"]},
        ("competing regex: launch setting conflict: mode is fixed to 'b', needs 'a'",),
    )


# A technique with no usable realization lists every realization tried.

def test_technique_without_usable_realization_lists_each_reason():
    unusable = technique("unusable", [Realization("regex", (regex(),), HARD),
                                      Realization("bias", (TokenBias(((1, -5.0),)),), HARD)])
    rejected = rejection_of(FakeEngine(), unusable, entries=[{"use": "unusable"}])
    assert rejected.reasons == ["unusable: no usable realization (regex: no mechanism declared for Constraint "
                                "in fake 1 | bias: bias: guarantee too weak)"]


def test_unknown_technique_is_rejected():
    assert rejection_of(FakeEngine(), entries=[{"use": "nothing"}]).reasons == ["nothing: unknown technique"]


def test_unknown_checkpoint_is_rejected():
    entries_profile = profile()
    bad = type(entries_profile)(**{**entries_profile.__dict__, "checkpoint": "missing"})
    with pytest.raises(Rejected) as caught:
        Planner(FakeEngine(), None, catalogue()).plan(bad, MODEL)
    assert caught.value.reasons == ["checkpoint 'missing' is not a variant of tiny"]
