"""Per-request resolution (ARCHITECTURE.md section 4.6, "Per request") and request validation (section 7)."""
import pytest

from fake_engine import FakeEngine, MODEL, catalogue, mask, technique
from polyagent_inference.api.normalize import normalize
from polyagent_inference.core.plan import RequestRejected
from polyagent_inference.core.planner import Planner
from polyagent_inference.core.primitives import Sampling
from polyagent_inference.core.request import RequestResolver
from polyagent_inference.core.technique import Guarantee, Policy, Realization
from fake_engine import profile

PRESET = technique("preset", [Realization("preset", (Sampling((("temperature", 0.5), ("top_p", 0.9))),), None)],
                   Policy.DEFAULT)
GUARD = technique("guard", [Realization("mask", (mask(),), Guarantee.HARD)], Policy.OPTIONAL)
STRICT = technique("strict", [Realization("mask", (mask(),), Guarantee.HARD)], Policy.ENFORCE)
MESSAGES = [{"role": "user", "content": "hi"}]


def resolver(engine=None, techniques=(PRESET, GUARD, STRICT)):
    entries = [{"use": cls.name} for cls in techniques]
    plan = Planner(engine or FakeEngine(), None, catalogue(*techniques)).plan(profile(*entries), MODEL)
    return RequestResolver(plan, engine or FakeEngine())


def resolve(body: dict, chosen=None):
    normalized = normalize({"model": "fake-profile", "messages": MESSAGES, **body})
    return (chosen or resolver()).resolve(normalized.caller, normalized.switched_off, normalized.request)[0]


def rejection(body: dict, chosen=None) -> RequestRejected:
    with pytest.raises(RequestRejected) as caught:
        resolve(body, chosen)
    return caught.value


def applied(resolution, name: str) -> dict:
    return next(entry for entry in resolution.applied if entry["technique"] == name)


def test_caller_value_wins_over_a_default_technique():
    assert resolve({"temperature": 0.1}).sampling["temperature"] == {"value": 0.1, "from": "caller"}


def test_default_technique_is_marked_overridden_for_the_caller_slot():
    assert applied(resolve({"temperature": 0.1}), "preset")["overridden"] == ["sampling.temperature"]


def test_default_technique_still_fills_the_free_slots():
    assert resolve({"temperature": 0.1}).sampling["top_p"] == {"value": 0.9, "from": "preset"}


def test_field_nobody_set_is_left_to_the_engine():
    assert resolve({}).sampling["seed"] == {"from": "engine_default"}


def test_optional_technique_can_be_switched_off():
    resolution = resolve({"polyagent": {"techniques": {"guard": False}}})
    assert applied(resolution, "guard") == {"technique": "guard", "switched_off": True}


def test_optional_technique_applies_unless_switched_off():
    assert applied(resolve({}), "guard")["realization"] == "mask"


def test_switching_off_an_enforce_technique_is_rejected():
    assert rejection({"polyagent": {"techniques": {"strict": False}}}).code == "unsupported_field"


def test_switching_off_a_default_technique_is_rejected():
    assert rejection({"polyagent": {"techniques": {"preset": False}}}).param == "polyagent.techniques.preset"


def test_unknown_field_is_rejected():
    assert rejection({"frobnicate": 1}).code == "unsupported_field"


def test_more_than_one_choice_is_rejected():
    assert rejection({"n": 2}).code == "unsupported_field"


def test_boolean_choice_count_is_rejected():
    assert rejection({"n": True}).param == "n"


def test_unknown_response_format_is_rejected():
    assert rejection({"response_format": {"type": "xml"}}).code == "unsupported_field"


def test_response_format_with_a_list_type_is_rejected():
    assert rejection({"response_format": {"type": ["json_schema"]}}).param == "response_format"


def test_differing_length_limits_are_rejected():
    assert rejection({"max_tokens": 5, "max_completion_tokens": 6}).param == "max_completion_tokens"


def test_length_limit_of_the_wrong_type_is_rejected():
    assert rejection({"max_tokens": [5]}).param == "max_tokens"


def test_agreeing_length_limits_become_one_field():
    sampling = resolve({"max_tokens": 5, "max_completion_tokens": 5}).sampling
    assert sampling["max_tokens"] == {"value": 5, "from": "caller"}


def test_response_format_without_a_declared_mechanism_is_unsupported():
    assert rejection({"response_format": {"type": "json_object"}}).code == "unsupported_field"


def test_reasoning_effort_becomes_a_reasoning_primitive():
    normalized = normalize({"model": "m", "messages": MESSAGES, "reasoning_effort": "low"})
    assert normalized.caller[0].primitive.values == (("effort", "low"),)


def test_reasoning_effort_must_be_a_string():
    assert rejection({"reasoning_effort": 3}).param == "reasoning_effort"


def test_reasoning_effort_without_a_declared_mechanism_is_unsupported():
    assert rejection({"reasoning_effort": "low"}).code == "unsupported_field"


@pytest.mark.parametrize("policy", [Policy.ENFORCE, Policy.OPTIONAL])
def test_earlier_default_leaves_room_for_a_required_setting(policy):
    sampling = Sampling((("temperature", 0.2),))
    fixed = technique("fixed", [Realization("fixed", (sampling,), None)], policy)
    choice = resolve({}, resolver(techniques=(PRESET, fixed)))
    assert (choice.sampling["temperature"], choice.sampling["top_p"], applied(choice, "preset")["overridden"]) == (
        {"value": 0.2, "from": "fixed"}, {"value": 0.9, "from": "preset"}, ["sampling.temperature"])
