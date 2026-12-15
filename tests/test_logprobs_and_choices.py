"""`logprobs`, `top_logprobs` and `n`: the schema, the declarations per release, the vLLM greedy refusal, the report of
where log-probabilities are read, and the gateway's checks over every choice (ARCHITECTURE.md sections 4.4, 5, 7, 8)."""
import dataclasses
import io
import json

import pytest

from fake_engine import MODEL
from polyagent_inference.api import chat
from polyagent_inference.api.chat import COMPLETIONS_PATH, ChatService
from polyagent_inference.api.normalize import FIELDS, normalize
from polyagent_inference.api.ops import OUTPUT_CHECKS
from polyagent_inference.api.server import Gateway
from polyagent_inference.core.engine import ChatRequest
from polyagent_inference.core.plan import Catalogue, RequestRejected
from polyagent_inference.core.planner import Planner
from polyagent_inference.core.primitives import Choices, LogProbs, Sampling
from polyagent_inference.core.request import RequestResolver
from polyagent_inference.core.technique import registry
from polyagent_inference.engines import output_probes
from polyagent_inference.engines.llamacpp.adapter import LlamaCpp
from polyagent_inference.engines.output_probes import OutputProbes
from polyagent_inference.engines.probe import ProbeTarget, guarded
from polyagent_inference.engines.sglang.adapter import SGLang
from polyagent_inference.engines.vllm.adapter import VLLM
from polyagent_inference.launch.store import Store
from polyagent_inference.profiles.schema import profile_from_dict
from thinker import THINKER, thinker_profile, thinker_store
from tiny_gguf import HAN_MIDDLE, SPACE_HELLO, write_gguf

BUILD = "0.35.0rc1.dev499+gf07ca0633"


def caller(**fields) -> list:
    return normalize({"model": "m", "messages": [{"role": "user", "content": "hi"}], **fields}).caller


def refusal(**fields) -> RequestRejected:
    with pytest.raises(RequestRejected) as caught:
        caller(**fields)
    return caught.value


# The schema.

@pytest.mark.parametrize("fields, primitive", [
    ({"logprobs": True}, LogProbs(None)), ({"logprobs": True, "top_logprobs": 20}, LogProbs(20)),
    ({"logprobs": True, "top_logprobs": 0}, LogProbs(0)), ({"n": 2}, Choices(2))])
def test_field_becomes_its_primitive(fields, primitive):
    assert [field.primitive for field in caller(**fields)] == [primitive]


@pytest.mark.parametrize("fields", [{"logprobs": False}, {"logprobs": None}, {"n": 1}])
def test_field_that_asks_for_nothing_becomes_nothing(fields):
    assert caller(**fields) == []


@pytest.mark.parametrize("fields, param", [
    ({"top_logprobs": 2}, "top_logprobs"), ({"logprobs": False, "top_logprobs": 2}, "top_logprobs"),
    ({"logprobs": True, "top_logprobs": 21}, "top_logprobs"), ({"logprobs": True, "top_logprobs": -1}, "top_logprobs"),
    ({"logprobs": True, "top_logprobs": True}, "top_logprobs"), ({"logprobs": "yes"}, "logprobs"),
    ({"n": 0}, "n"), ({"n": 2.0}, "n"), ({"n": True}, "n")])
def test_refused_field(fields, param):
    assert refusal(**fields).param == param


# Declarations: every release carries both; where log-probabilities are read relative to a mask differs.

QWEN2 = dataclasses.replace(MODEL, family="qwen2")


@pytest.mark.parametrize("engine, model, taken", [
    (LlamaCpp("b13043"), QWEN2, "before the token mask"), (SGLang("1.0.0"), QWEN2, "after the token mask"),
    (VLLM(BUILD), THINKER, "before the token mask")])
def test_each_release_declares_where_it_reads_log_probabilities(engine, model, taken):
    assert engine.declared(LogProbs, model)[0].limits == {"taken": taken}


@pytest.mark.parametrize("engine, model", [(LlamaCpp("b13043"), QWEN2), (SGLang("1.0.0"), QWEN2),
                                           (VLLM(BUILD), THINKER)])
def test_each_release_sends_the_standard_fields(engine, model):
    lowerings = [engine.resolve(primitive, model, None) for primitive in (LogProbs(3), Choices(2))]
    body = engine.build_request(ChatRequest("m", ({"role": "user", "content": "hi"},)), lowerings)
    assert (body["logprobs"], body["top_logprobs"], body["n"]) == (True, 3, 2)


def test_top_logprobs_is_left_out_when_not_given():
    lowering = LlamaCpp("b13043").resolve(LogProbs(None), QWEN2, None)
    assert lowering.request == {"logprobs": True}


# vLLM: more than one choice at temperature 0 is a declared combination, judged on the effective temperature.

def vllm_resolve(tmp_path, **fields):
    catalogue_ = Catalogue(registry(), FIELDS, tuple(OUTPUT_CHECKS))
    entries = ({"use": "sampling_preset", "params": {"task": "chat"}},)
    plan = Planner(VLLM(BUILD), thinker_store(tmp_path), catalogue_).plan(thinker_profile(*entries), THINKER)
    normalized = normalize({"model": "m", "messages": [{"role": "user", "content": "hi"}], **fields})
    return RequestResolver(plan, VLLM(BUILD)).resolve(normalized.caller, normalized.switched_off, normalized.request)[0]


def test_choices_at_temperature_zero_are_refused_on_vllm(tmp_path):
    with pytest.raises(RequestRejected) as caught:
        vllm_resolve(tmp_path, n=2, temperature=0)
    assert caught.value.reasons == ["Choices with Sampling: n must be 1 when using greedy sampling: the engine refuses "
                                    "more choices at temperature 0"]


def test_choices_at_the_preset_temperature_are_served_on_vllm(tmp_path):
    assert any(isinstance(primitive, Choices) for primitive in vllm_resolve(tmp_path, n=2).primitives())


def test_one_choice_at_temperature_zero_is_served_on_vllm(tmp_path):
    assert vllm_resolve(tmp_path, temperature=0).sampling["temperature"] == {"value": 0, "from": "caller"}


def test_greedy_condition_reads_only_a_zero_temperature():
    combination = VLLM(BUILD).incompatible()[1]
    assert (combination.present([Choices(2), Sampling((("temperature", 0.0),))]),
            combination.present([Choices(2), Sampling((("top_p", 0.5),))])) == (True, False)


# The gateway over llama.cpp: bounds, the report and the checks of every choice.

PROFILE = {
    "name": "tiny-chat", "model": "tiny", "checkpoint": "q",
    "engine": {"name": "llamacpp", "release": "b13043", "image": "example/llama:b13043"},
    "hardware": {"gpus": 0, "cpus": 2}, "serving": {"context_tokens": 64, "parallel": 2},
    "techniques": [{"use": "script_guard", "params": {"forbid": ["Han"]}, "policy": "optional"}],
}
TWO_ANSWERS = {"id": "c1", "object": "chat.completion", "created": 1, "usage": {"completion_tokens": 3},
               "choices": [{"index": 0, "message": {"role": "assistant", "content": "中a"}, "finish_reason": "stop"},
                           {"index": 1, "message": {"role": "assistant", "content": "a"}, "finish_reason": "stop"}]}


def chunk(index: int, text: str, finish: str | None = None) -> bytes:
    body = {"id": "c1", "object": "chat.completion.chunk", "created": 1,
            "choices": [{"index": index, "delta": {"content": text}, "finish_reason": finish}]}
    return f"data: {json.dumps(body)}\n\n".encode("utf-8")


INTERLEAVED = (chunk(0, "a") + chunk(1, "中") + chunk(0, "b", "stop") + chunk(1, "中", "stop")
               + b"data: [DONE]\n\n")


@pytest.fixture
def gateway(tmp_path):
    store = Store(tmp_path)
    write_gguf(store.checkpoint_path(QWEN2.artifacts[0]), ["a", HAN_MIDDLE, SPACE_HELLO])
    engine = LlamaCpp("b13043")
    plan = Planner(engine, store, Catalogue(registry(), FIELDS, tuple(OUTPUT_CHECKS))).plan(
        profile_from_dict(PROFILE), QWEN2)
    return Gateway({"tiny-chat": ChatService(plan, engine, "http://engine.invalid:8080")})


@pytest.fixture
def sent(monkeypatch):
    bodies = []

    def answer(method, url, request=None, timeout=600):
        bodies.append(request)
        return 200, TWO_ANSWERS

    monkeypatch.setattr(chat, "request_json", answer)
    return bodies


def post(gateway, **fields):
    request = {"model": "tiny-chat", "messages": [{"role": "user", "content": "hi"}], **fields}
    return gateway.post(COMPLETIONS_PATH, json.dumps(request).encode("utf-8"))


def test_checks_run_on_every_choice(gateway, sent):
    assert post(gateway, n=2).body["polyagent"]["checks"] == [
        {"check": "script_count", "count": 1, "index": 0}, {"check": "script_count", "count": 0, "index": 1}]


def test_choices_and_usage_pass_through(gateway, sent):
    body = post(gateway, n=2).body
    assert (body["choices"], body["usage"]) == (TWO_ANSWERS["choices"], TWO_ANSWERS["usage"])


def test_n_reaches_the_engine(gateway, sent):
    post(gateway, n=2)
    assert sent[0]["n"] == 2


def test_more_choices_than_the_profile_runs_at_once_are_refused(gateway, sent):
    reply = post(gateway, n=3)
    assert (reply.status, reply.body["error"]["param"], sent) == (400, "n", [])


def test_streamed_choices_are_checked_apart(gateway, monkeypatch):
    monkeypatch.setattr(chat, "open_stream", lambda url, request, timeout=600: io.BytesIO(INTERLEAVED))
    events = [json.loads(event.decode("utf-8")[len("data:"):]) for event in post(gateway, n=2, stream=True).body
              if b"[DONE]" not in event]
    assert events[-1]["polyagent"]["checks"] == [
        {"check": "script_count", "count": 0, "index": 0}, {"check": "script_count", "count": 2, "index": 1}]


def test_report_says_where_log_probabilities_were_read_under_the_mask(gateway, sent):
    assert post(gateway, logprobs=True).body["polyagent"]["caller"] == [
        {"field": "logprobs", "primitive": "LogProbs", "via": "logprobs", "taken": "before the token mask"}]


def test_report_names_no_order_without_a_mask(gateway, sent):
    reply = post(gateway, logprobs=True, polyagent={"techniques": {"script_guard": False}})
    assert "taken" not in reply.body["polyagent"]["caller"][0]


def test_logprobs_reach_the_engine(gateway, sent):
    post(gateway, logprobs=True, top_logprobs=2)
    assert (sent[0]["logprobs"], sent[0]["top_logprobs"]) == (True, 2)


# The output probes, on a stubbed engine transport.

TARGET = ProbeTarget("http://engine.invalid:1", "1", 64, 2, "", "")


@pytest.fixture
def engine(monkeypatch):
    queue = []

    def respond(method, url, body=None, timeout=0):
        return queue.pop(0)

    monkeypatch.setattr(output_probes, "request_json", respond)
    monkeypatch.setattr("polyagent_inference.engines.probe.request_json", respond)
    return queue


def entry(alternatives: int) -> dict:
    return {"token": "a", "logprob": -0.1, "top_logprobs": [{"token": "a", "logprob": -0.1}] * alternatives}


def run(engine, name: str, *answers) -> bool:
    engine.extend(answers)
    return guarded(name, getattr(OutputProbes("m"), name))(TARGET).passed


def logprob_answer(*entries) -> tuple[int, dict]:
    return 200, {"choices": [{"logprobs": {"content": list(entries)}}], "usage": {"completion_tokens": len(entries)}}


def test_logprobs_passes_with_two_alternatives_per_token(engine):
    assert run(engine, "logprobs", logprob_answer(entry(2), entry(2)))


def test_logprobs_fails_with_missing_alternatives(engine):
    assert not run(engine, "logprobs", logprob_answer(entry(2), entry(0)))


def test_choices_passes_on_two_indexed_choices(engine):
    assert run(engine, "choices", (200, {"choices": [{"index": 1}, {"index": 0}]}))


def test_choices_greedy_passes_on_a_refusal(engine):
    assert run(engine, "choices_greedy", (400, {"error": {"message": "n must be 1 when using greedy sampling"}}))


def test_choices_fails_on_one_answer(engine):
    assert not run(engine, "choices", (200, {"choices": [{"index": 0, "message": {"content": "The sea is calm."}}]}))


def test_choices_greedy_fails_when_the_engine_serves_the_choices(engine):
    assert not run(engine, "choices_greedy", (200, {"choices": [{"index": 0}, {"index": 1}]}))


def test_choices_greedy_fails_on_an_unrelated_refusal(engine):
    assert not run(engine, "choices_greedy", (400, {"error": {"message": "1 validation error: messages: field required"}}))
