"""Complete request selection, including a field limit that appears only when the adapter builds the body."""
import re
from dataclasses import replace

import pytest

from fake_engine import MODEL, FakeEngine, capability, catalogue, constraint_capability, profile
from tiny_gguf import HAN_MIDDLE, write_gguf
from polyagent_inference.api.chat import ChatService
from polyagent_inference.core.engine import Evidence, Incompatible, OutputCoverage
from polyagent_inference.core.plan import RequestRejected
from polyagent_inference.core.planner import Planner
from polyagent_inference.core.primitives import Constraint, LogProbs, Sampling, TokenBias, TokenMask
from polyagent_inference.engines.common import JSON_FORMAT_FIELDS, request_lowering
from polyagent_inference.engines.probe import SCHEMA_FORMAT
from polyagent_inference.launch.store import Store
from polyagent_inference.techniques.quality.sampling_preset import SamplingPreset
from polyagent_inference.techniques.quality.script_guard import ScriptGuard

CYRILLIC_ZHE = "Ðĸ"   # d0 96 in byte-level BPE
CHAT = {"model": "fake-profile", "messages": [{"role": "user", "content": "hi"}]}
BIAS = {"logit_bias": {"0": 1}}
GUARD = {"use": "script_guard", "params": {"forbid": ["han"]}, "policy": "optional"}


class GrammarFirst(ScriptGuard):
    def realizations(self, model, params, preparation):
        return list(reversed(super().realizations(model, params, preparation)))


class SecondGuard(ScriptGuard):
    name = "second"


class TinyEngine(FakeEngine):
    """The fixture counts masked and biased tokens against one shared limit."""

    def __init__(self, conflicts=(), limit=None, coverage=OutputCoverage.CHARACTERS):
        grammar = replace(constraint_capability("grammar", "grammar"), coverage=OutputCoverage.CHARACTERS)
        super().__init__([grammar, constraint_capability("json_schema", "schema"), capability(LogProbs, "logprobs")],
                         conflicts)
        self.limit = limit
        self.coverage = coverage

    def capabilities(self):
        return [replace(item, coverage=self.coverage) if item.primitive is TokenMask else item
                for item in super().capabilities()]

    def lower(self, capability, wanted):
        item = wanted.primitive
        if isinstance(item, Constraint) and item.kind == "json_schema":
            return request_lowering(capability, JSON_FORMAT_FIELDS[item.kind](item.value))
        if isinstance(item, Sampling):
            return request_lowering(capability, dict(item.values))
        if isinstance(item, TokenBias):
            return request_lowering(capability, {"logit_bias": dict(item.bias)})
        if isinstance(item, TokenMask):
            return request_lowering(capability, {"logit_bias": dict.fromkeys(item.ids(), False)})
        return super().lower(capability, wanted)

    def build_request(self, request, lowerings):
        body = {}
        for lowering in lowerings:
            if "logit_bias" in lowering.request:
                body.setdefault("logit_bias", {}).update(lowering.request["logit_bias"])
            else:
                body.update(lowering.request)
        if self.limit is not None and len(body.get("logit_bias", {})) > self.limit:
            raise RequestRejected("unrealizable", ["merged bias over limit"], "logit_bias")
        return body


def conflict(*kinds, condition=None):
    return Incompatible(frozenset(kinds), "fixture conflict", Evidence.doc("fixture"), condition)


def service(tmp_path, engine, *more, guard=ScriptGuard, policy="optional"):
    store = Store(tmp_path)
    write_gguf(store.checkpoint_path(MODEL.artifacts[0]), ["a", HAN_MIDDLE, CYRILLIC_ZHE])
    techniques = catalogue(guard, SamplingPreset, SecondGuard)
    plan = Planner(engine, store, techniques).plan(profile({**GUARD, "policy": policy}, *more), MODEL)
    return ChatService(plan, engine, "http://unused.invalid")


def test_candidates_accept_exactly_the_same_alphabet(tmp_path):
    # Every piece is one complete character and the grammar repeats a single negated class.
    chat = service(tmp_path, TinyEngine())
    pieces = Store(tmp_path).vocabulary(MODEL.artifacts[0])
    chars = [token.decode() for token in pieces]
    mask, grammar = chat.plan.menu["script_guard"]
    banned = mask.primitives[0].ids()
    expression = grammar.primitives[0].value.removeprefix("root ::= ")
    allowed = [letter for letter in chars if re.fullmatch(expression, letter)]
    assert allowed == [letter for token, letter in enumerate(chars) if token not in banned] == ["a", "Ж"]


def test_preserves_caller_bias_when_first_candidate_conflicts(tmp_path):
    engine = TinyEngine([conflict(TokenMask, TokenBias)])
    prepared = service(tmp_path, engine)._prepare({**CHAT, **BIAS})
    assert (prepared.engine_body["logit_bias"], "grammar" in prepared.engine_body) == ({0: 1.0}, True)


def test_only_selected_body_and_checks_reach_the_caller(tmp_path):
    chat = service(tmp_path, TinyEngine(limit=1))
    sent = []

    def answer(prepared):
        sent.append(prepared.engine_body)
        return 200, {"choices": [{"index": 0, "message": {"content": "a"}, "finish_reason": "stop"}]}

    chat._send = answer
    reply = chat.complete({**CHAT, **BIAS})
    report = reply.body["polyagent"]
    assert (len(sent), sent[0]["logit_bias"], "grammar" in sent[0], report["checks"],
            [entry["realization"] for entry in report["applied"]]) == (
        1, {0: 1.0}, True, [{"check": "script_count", "count": 0}], ["grammar"])


def test_later_default_can_rule_out_the_first_choice(tmp_path):
    def cold(items):
        return any(isinstance(item, Sampling) and dict(item.values).get("temperature") == 0.5 for item in items)

    engine = TinyEngine([conflict(TokenMask, Sampling, condition=cold)])
    chat = service(tmp_path, engine, {"use": "sampling_preset", "params": {"task": "chat"}})
    preset = chat._prepare(CHAT).engine_body
    caller = chat._prepare({**CHAT, "temperature": 0.8}).engine_body
    assert (preset["temperature"], "grammar" in preset, caller["temperature"], "grammar" in caller) == (
        0.5, True, 0.8, False)


@pytest.mark.parametrize("limit,expected", [(1, ["token_mask", "grammar"]), (0, None)])
def test_preference_and_exhaustion_with_two_techniques(tmp_path, limit, expected):
    chat = service(tmp_path, TinyEngine(limit=limit), {"use": "second", "params": {"forbid": ["cyrillic"]}})
    if expected is None:
        reply = chat.complete(CHAT)
        assert (reply.status, reply.body["error"]["code"]) == (400, "unrealizable")
        return
    assert [item["realization"] for item in chat._prepare(CHAT).resolution.applied] == expected


def test_revisits_an_earlier_technique_when_no_later_candidate_works(tmp_path):
    first_mask = conflict(TokenMask, condition=lambda items: isinstance(items[0], TokenMask) and 1 in items[0].ids())
    chat = service(tmp_path, TinyEngine([first_mask]), {"use": "second", "params": {"forbid": ["cyrillic"]}})
    assert [item["realization"] for item in chat._prepare(CHAT).resolution.applied] == ["grammar", "token_mask"]


@pytest.mark.parametrize("coverage", [None, OutputCoverage.TOKENS])
def test_unknown_or_different_effect_cannot_rescue_a_conflict(tmp_path, coverage):
    chat = service(tmp_path, TinyEngine([conflict(TokenMask, TokenBias)], coverage=coverage))
    reply = chat.complete({**CHAT, **BIAS})
    assert (reply.status, reply.body["error"]["code"]) == (400, "unrealizable")


def test_all_candidates_fail_including_format_slot(tmp_path):
    chat = service(tmp_path, TinyEngine(limit=1))
    reply = chat.complete({**CHAT, **BIAS, "response_format": SCHEMA_FORMAT})
    assert reply.body["error"]["polyagent"]["reasons"] == [
        "merged bias over limit", "script_guard: grammar: slot conflict on format"]


def test_explicit_disable_keeps_one_observation_and_no_fallback(tmp_path):
    chat = service(tmp_path, TinyEngine(limit=1))
    body = {**CHAT, **BIAS, "polyagent": {"techniques": {"script_guard": False}}}
    prepared = chat._prepare(body)
    assert (len(prepared.resolution.gateway), "grammar" in prepared.engine_body,
            prepared.engine_body["logit_bias"]) == (1, False, {0: 1.0})


def test_default_cannot_be_dropped_by_switching_to_an_overridden_slot(tmp_path):
    chat = service(tmp_path, TinyEngine(limit=1), policy="default")
    with pytest.raises(RequestRejected) as failed:
        chat._prepare({**CHAT, **BIAS, "response_format": SCHEMA_FORMAT})
    assert failed.value.reasons == ["merged bias over limit"]


@pytest.mark.parametrize("guard", [ScriptGuard, GrammarFirst])
def test_preference_cannot_change_acceptance_with_a_caller_format(tmp_path, guard):
    chat = service(tmp_path, TinyEngine(), guard=guard)
    body = chat._prepare({**CHAT, "response_format": SCHEMA_FORMAT}).engine_body
    assert ("logit_bias" in body, body["response_format"]) == (True, SCHEMA_FORMAT)


def test_format_conflict_cannot_switch_to_a_token_only_mask(tmp_path):
    chat = service(tmp_path, TinyEngine(coverage=OutputCoverage.TOKENS), guard=GrammarFirst)
    reply = chat.complete({**CHAT, "response_format": SCHEMA_FORMAT})
    assert (reply.status, reply.body["error"]["code"]) == (400, "unrealizable")


def test_non_equivalent_grammar_is_excluded_from_the_launched_menu(tmp_path):
    chat = service(tmp_path, TinyEngine(coverage=OutputCoverage.TOKENS))
    assert [item.realization.name for item in chat.plan.menu["script_guard"]] == ["token_mask"]


def test_unrelated_failure_does_not_trigger_a_second_build(tmp_path):
    engine = TinyEngine()
    attempts = []

    def fail(request, lowerings):
        attempts.append(request)
        raise RequestRejected("unsupported_field", ["invalid field"])

    engine.build_request = fail
    reply = service(tmp_path, engine).complete(CHAT)
    assert (len(attempts), reply.body["error"]["code"]) == (1, "unsupported_field")


def test_failed_build_leaves_the_same_body_and_report_as_the_winner_alone(tmp_path):
    chat = service(tmp_path, TinyEngine(limit=1))
    combined = chat._prepare({**CHAT, **BIAS, "logprobs": True})
    grammar = chat.plan.menu["script_guard"][1]
    plan = replace(chat.plan, menu={"script_guard": (grammar,)})
    single = ChatService(plan, chat.engine, "http://unused.invalid")
    assert combined == single._prepare({**CHAT, **BIAS, "logprobs": True})
