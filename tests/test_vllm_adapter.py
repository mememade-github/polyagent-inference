"""The vLLM adapter at release 0.35.0rc1.dev499+gf07ca0633: declarations, launch, request fields, responses."""
import dataclasses
import json

import pytest

from fake_engine import technique
from polyagent_inference.api import chat
from polyagent_inference.api.chat import ChatService
from polyagent_inference.api.normalize import FIELDS
from polyagent_inference.api.ops import OUTPUT_CHECKS
from polyagent_inference.core.engine import ChatRequest, Unsupported
from polyagent_inference.core.plan import Catalogue, Rejected, RequestRejected
from polyagent_inference.core.planner import Planner
from polyagent_inference.core.primitives import (ArtifactRef, Constraint, KVCachePrecision, Phase, Reasoning,
                                                 ReasoningBudget, Speculation, TokenBias, TokenMask, Weights)
from polyagent_inference.core.technique import Guarantee, Realization, registry
from polyagent_inference.engines.probe import ProbeTarget
from polyagent_inference.engines.vllm import adapter, probes
from polyagent_inference.engines.vllm.adapter import VLLM, release_of, render_setting
from polyagent_inference.launch.store import Store
from thinker import HARDWARE, THINKER, thinker_profile, thinker_store

BUILD = "0.35.0rc1.dev499+gf07ca0633"
REQUEST = ChatRequest("thinker-chat", ({"role": "user", "content": "hi"},))
ANSWER = Constraint("json_schema", {"type": "object"}, Phase.ANSWER)
WHOLE = Constraint("grammar", "root ::= x", Phase.ALL, "gbnf")
IN_REASONING = "--structured-outputs-config.enable_in_reasoning"
NON_REASONING = dataclasses.replace(THINKER, traits=frozenset(), reasoning=None)


@pytest.fixture
def engine():
    return VLLM(BUILD)


def plan(tmp_path, *entries, techniques=None, hardware=None, model=THINKER):
    catalogue = Catalogue({**registry(), **(techniques or {})}, FIELDS, tuple(OUTPUT_CHECKS))
    profile = thinker_profile(*entries, hardware=hardware)
    return Planner(VLLM(BUILD), thinker_store(tmp_path), catalogue).plan(profile, model)


# Releases.

def test_undeclared_release_is_refused():
    with pytest.raises(ValueError, match="no declarations for release 'v9.9.9'"):
        VLLM("v9.9.9")


def test_build_reports_its_version_as_its_release():
    assert release_of(BUILD) == BUILD


def test_unknown_version_is_returned_as_reported():
    assert release_of("1.2.3") == "1.2.3"


def test_build_evidence_is_a_probe_or_an_installed_file():
    capabilities = adapter.DECLARATIONS[BUILD].CAPABILITIES
    assert all(capability.evidence.kind == "probe" or capability.evidence.ref.startswith("installed vllm/")
               for capability in capabilities)


def test_script_grammar_mechanism_rests_on_its_probe():
    grammar = [capability for capability in adapter.DECLARATIONS[BUILD].CAPABILITIES
               if capability.via == "structured_outputs" and capability.variant == "enable_in_reasoning unset"]
    assert grammar[0].evidence.ref == "constraint_script_grammar"


# Families.

def test_family_outside_the_table_is_unsupported(engine):
    stranger = dataclasses.replace(THINKER, family="other")
    assert engine.resolve(Weights("safetensors", "X"), stranger, None).reasons == (
        f"family other is not declared for Weights in vllm {BUILD}",)


def test_gguf_weights_are_not_loaded(engine):
    assert isinstance(engine.resolve(Weights("gguf", "X", "x.gguf"), THINKER, None), Unsupported)


def test_qwen4_weights_launch_with_its_reasoning_parser(engine):
    settings = engine.resolve(Weights("safetensors", "Tiny-Thinker"), THINKER, None).launch.settings
    assert (settings["model"], settings["--reasoning-parser"]) == ("/models/Tiny-Thinker", "qwen4")


def test_cache_precision_adds_the_family_indexer_type(engine):
    assert engine.resolve(KVCachePrecision("nvfp4"), THINKER, None).launch.settings == {
        "--kv-cache-dtype": "nvfp4", "--attention-config.indexer_kv_dtype": "fp8"}


def test_speculation_becomes_a_json_config(engine):
    settings = engine.resolve(Speculation("mtp", 1), THINKER, None).launch.settings
    assert json.loads(settings["--speculative-config"]) == {"method": "mtp", "num_speculative_tokens": 1}


# Constraints and the launch option that decides their phase (section 4.4).

def test_answer_phase_constraint_keeps_the_default_launch_option(engine):
    assert engine.resolve(ANSWER, THINKER, Guarantee.HARD).launch.settings == {IN_REASONING: None}


def test_whole_output_constraint_needs_the_launch_option(engine):
    assert engine.resolve(WHOLE, THINKER, Guarantee.HARD).launch.settings == {IN_REASONING: "true"}


def test_whole_output_constraint_conflicts_with_a_fixed_default(engine):
    result = engine.resolve(WHOLE, THINKER, Guarantee.HARD, {IN_REASONING: None})
    assert (f"structured_outputs [enable_in_reasoning=true]: launch setting conflict: {IN_REASONING} is fixed to None"
            in result.reasons)


def test_answer_phase_is_the_whole_output_for_a_model_that_does_not_reason(engine):
    whole = Constraint("json_schema", {"type": "object"}, Phase.ALL)
    assert engine.resolve(whole, NON_REASONING, Guarantee.HARD).launch.settings == {IN_REASONING: None}


def test_gbnf_grammar_goes_into_structured_outputs(engine):
    grammar = Constraint("grammar", 'root ::= "a"', Phase.ANSWER, "gbnf")
    request = engine.resolve(grammar, THINKER, Guarantee.HARD).request
    assert request == {"structured_outputs": {"grammar": 'root ::= "a"'}}


def test_regular_expression_constraint_is_not_declared(engine):
    assert isinstance(engine.resolve(Constraint("regex", "x", Phase.ANSWER), THINKER, Guarantee.HARD), Unsupported)


def test_whole_output_technique_takes_the_option_from_response_format(tmp_path):
    whole = technique("whole_format", [Realization("grammar", (WHOLE,), Guarantee.HARD)])
    result = plan(tmp_path, {"use": "whole_format"}, techniques={"whole_format": whole})
    assert isinstance(result.caller_fields["response_format"], Unsupported)


# Biases, reasoning, masks.

def test_bias_over_the_entry_limit_is_unsupported(engine):
    bias = TokenBias(tuple((token, -1.0) for token in range(1025)))
    assert "logit_bias: limit exceeded: 1025 entries, at most 1024" in engine.resolve(bias, THINKER, None).reasons


def test_bias_does_not_meet_a_hard_need(engine):
    assert isinstance(engine.resolve(TokenBias(((1, -100.0),)), THINKER, Guarantee.HARD), Unsupported)


def test_merged_bias_over_the_limit_is_rejected(engine):
    halves = [engine.resolve(TokenBias(tuple((token, -1.0) for token in range(start, start + 600))), THINKER, None)
              for start in (0, 600)]
    with pytest.raises(RequestRejected, match="logit_bias has 1200 entries, at most 1024"):
        engine.build_request(REQUEST, halves)


def test_merged_bias_at_the_limit_is_sent(engine):
    halves = [engine.resolve(TokenBias(tuple((token, -1.0) for token in range(start, start + 512))), THINKER, None)
              for start in (0, 512)]
    assert len(engine.build_request(REQUEST, halves)["logit_bias"]) == 1024


def test_gateway_answers_an_over_limit_bias_with_400_and_sends_nothing(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(chat, "request_json", lambda *arguments, **options: sent.append(arguments) or (200, {}))
    service = ChatService(plan(tmp_path), VLLM(BUILD), "http://engine.invalid:8000")
    body = {"model": "thinker-chat", "messages": [{"role": "user", "content": "hi"}],
            "logit_bias": {str(token): -1 for token in range(1025)}}
    assert (service.complete(body).status, sent) == (400, [])


def test_reasoning_effort_outside_the_declared_values_is_unsupported(engine):
    assert isinstance(engine.resolve(Reasoning((("effort", "off"),)), THINKER, None), Unsupported)


def test_reasoning_effort_becomes_the_request_field(engine):
    assert engine.resolve(Reasoning((("effort", "low"),)), THINKER, None).request == {"reasoning_effort": "low"}


def test_reasoning_budget_becomes_the_request_field(engine):
    assert engine.resolve(ReasoningBudget(256), THINKER, None).request == {"thinking_token_budget": 256}


# The reasoning policy against a caller's reasoning_effort: the effort is replaced; the budget stays unless the
# caller turns reasoning off.

POLICY = {"use": "reasoning_policy", "params": {"effort": "low", "budget": 256}, "policy": "default"}


@pytest.fixture
def sent_bodies(tmp_path, monkeypatch):
    """Engine bodies of one request each, sent with the policy above and the caller's extra fields."""
    sent = []
    answer = {"choices": [{"index": 0, "message": {"content": "a"}, "finish_reason": "stop"}]}
    monkeypatch.setattr(chat, "request_json", lambda method, url, body=None, timeout=600: sent.append(body)
                        or (200, answer))
    service = ChatService(plan(tmp_path, POLICY), VLLM(BUILD), "http://engine.invalid:8000")

    def send(**extra) -> dict:
        service.complete({"model": "thinker-chat", "messages": [{"role": "user", "content": "hi"}], **extra})
        return sent[-1]

    return send


def reasoning_fields(body: dict) -> dict:
    return {name: body[name] for name in ("reasoning_effort", "thinking_token_budget") if name in body}


def test_policy_sends_its_effort_and_budget(sent_bodies):
    assert reasoning_fields(sent_bodies()) == {"reasoning_effort": "low", "thinking_token_budget": 256}


def test_caller_effort_replaces_the_effort_and_keeps_the_budget(sent_bodies):
    assert reasoning_fields(sent_bodies(reasoning_effort="high")) == {
        "reasoning_effort": "high", "thinking_token_budget": 256}


def test_caller_turning_reasoning_off_drops_the_budget(sent_bodies):
    assert reasoning_fields(sent_bodies(reasoning_effort="none")) == {"reasoning_effort": "none"}


def test_report_lists_only_slots_the_policy_set(tmp_path, monkeypatch):
    answer = {"choices": [{"index": 0, "message": {"content": "a"}, "finish_reason": "stop"}]}
    monkeypatch.setattr(chat, "request_json", lambda method, url, body=None, timeout=600: (200, answer))
    policy = {"use": "reasoning_policy", "params": {"effort": "none"}, "policy": "default"}
    service = ChatService(plan(tmp_path, policy), VLLM(BUILD), "http://engine.invalid:8000")
    reply = service.complete({"model": "thinker-chat", "messages": [{"role": "user", "content": "hi"}],
                              "reasoning_effort": "none"})
    entry = next(entry for entry in reply.body["polyagent"]["applied"] if entry["technique"] == "reasoning_policy")
    assert entry["overridden"] == ["reasoning.effort"]


def mask(tmp_path, key: str, phase: Phase) -> TokenMask:
    path = tmp_path / f"{key}.json"
    path.write_text("[1]", encoding="utf-8")
    return TokenMask((ArtifactRef(key, str(path)),), phase)


def test_answer_mask_is_named_in_vllm_xargs(engine, tmp_path):
    lowering = engine.resolve(mask(tmp_path, "han", Phase.ANSWER), THINKER, Guarantee.HARD)
    assert lowering.request == {"vllm_xargs": {"polyagent_mask_answer": ["han"]}}


def test_mask_launch_mounts_the_plugin_and_the_mask_folder(engine, tmp_path):
    lowering = engine.resolve(mask(tmp_path, "han", Phase.ALL), THINKER, Guarantee.HARD)
    assert [(mount.source, mount.target) for mount in lowering.launch.additions] == [
        ("plugins", "/polyagent/plugins"), (str(tmp_path), "/polyagent/masks")]


def test_masks_of_both_phases_share_one_xargs_field(engine, tmp_path):
    lowerings = [engine.resolve(mask(tmp_path, key, phase), THINKER, Guarantee.HARD)
                 for key, phase in (("han", Phase.ALL), ("kana", Phase.ANSWER), ("hangul", Phase.ALL))]
    assert engine.build_request(REQUEST, lowerings)["vllm_xargs"] == {
        "polyagent_mask_all": ["han", "hangul"], "polyagent_mask_answer": ["kana"]}


def test_request_names_the_served_model(engine):
    assert engine.build_request(REQUEST, [])["model"] == adapter.SERVED_MODEL_NAME


def test_two_constraints_writing_one_field_raise(engine):
    lowerings = [engine.resolve(ANSWER, THINKER, Guarantee.HARD)] * 2
    with pytest.raises(ValueError, match="response_format"):
        engine.build_request(REQUEST, lowerings)


# Launch arguments.

def test_boolean_settings_render_as_flags():
    assert [render_setting("--a", True), render_setting("--b-c", False), render_setting("--d", None),
            render_setting("--e", 3)] == [["--a"], ["--no-b-c"], [], ["--e", "3"]]


def test_shared_gpu_fixes_the_cache_and_uses_the_budget(tmp_path):
    arguments = plan(tmp_path).launch.arguments
    assert arguments[-3:] == ("--no-enable-extensible-kv-cache", "--gpu-memory-utilization", "0.875")


def test_model_folder_is_the_first_argument(tmp_path):
    assert plan(tmp_path).launch.arguments[0] == "/models/Tiny-Thinker"


def test_launch_without_gpus_is_rejected(tmp_path):
    with pytest.raises(Rejected, match="GPU launches only"):
        plan(tmp_path, hardware={"cpus": 4})


def test_launch_asks_for_gpus_and_shared_memory(tmp_path):
    launch = plan(tmp_path).launch
    assert (launch.gpus, launch.shm_gb) == (True, HARDWARE["shm_gb"])


def test_launch_raises_the_engine_ready_timeout(tmp_path):
    assert plan(tmp_path).launch.environment["VLLM_ENGINE_READY_TIMEOUT_S"] == "1800"


def test_process_techniques_reach_the_launch(tmp_path):
    entries = [{"use": "kv_cache_precision", "params": {"dtype": "fp8"}},
               {"use": "speculative_decoding", "params": {"method": "mtp", "tokens": 1}}]
    arguments = plan(tmp_path, *entries).launch.arguments
    assert {"--kv-cache-dtype", "fp8", "--speculative-config"} <= set(arguments)


def test_ngram_speculation_carries_its_lookup_window(engine):
    settings = engine.resolve(Speculation("ngram", 4, 5, 5), THINKER, None).launch.settings
    assert json.loads(settings["--speculative-config"]) == {
        "method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_min": 5, "prompt_lookup_max": 5}


def test_ngram_without_a_lookup_window_keeps_the_engine_default(engine):
    settings = engine.resolve(Speculation("ngram", 4), THINKER, None).launch.settings
    assert json.loads(settings["--speculative-config"]) == {"method": "ngram", "num_speculative_tokens": 4}


def test_ngram_profile_reaches_the_launch(tmp_path):
    entry = {"use": "speculative_decoding", "params": {"method": "ngram", "tokens": 4, "lookup_min": 5,
                                                       "lookup_max": 5}}
    arguments = list(plan(tmp_path, entry).launch.arguments)
    assert json.loads(arguments[arguments.index("--speculative-config") + 1])["method"] == "ngram"


def test_no_technique_launches_the_prefix_cache_flag(tmp_path):
    entries = [{"use": "kv_cache_precision", "params": {"dtype": "nvfp4"}},
               {"use": "reasoning_policy", "params": {"budget": 256}}]
    assert "--enable-prefix-caching" not in plan(tmp_path, *entries).launch.arguments


def test_missing_mask_vocabulary_and_invalid_preset_are_both_reported(tmp_path, engine):
    profile = thinker_profile({"use": "script_guard", "params": {"forbid": ["Han"]}},
                              {"use": "sampling_preset", "params": {"task": "unknown"}})
    planner = Planner(engine, Store(tmp_path), Catalogue(registry(), FIELDS, tuple(OUTPUT_CHECKS)))
    with pytest.raises(Rejected) as caught:
        planner.plan(profile, THINKER)
    assert caught.value.reasons == [
        f"script_guard: checkpoint owner/Tiny-Thinker is not at {tmp_path}/models/Tiny-Thinker; run `fetch` first",
        "sampling_preset: model thinker has no sampling preset for task 'unknown'",
    ]


def test_answer_phase_guard_lowers_to_the_plugin(tmp_path):
    entry = {"use": "script_guard", "params": {"forbid": ["Han"], "phase": "answer"}, "policy": "optional"}
    environment = plan(tmp_path, entry).launch.environment
    assert (environment["PYTHONPATH"], environment["POLYAGENT_MASK_DIR"]) == (
        "/polyagent/plugins/vllm/src", "/polyagent/masks")


def test_the_guard_writes_its_tail_rule_beside_its_mask(tmp_path):
    plan(tmp_path, {"use": "script_guard", "params": {"forbid": ["Han"], "phase": "answer"}})
    folder = tmp_path / "home" / "derived" / "Tiny-Thinker"
    masks = sorted(path.name for path in folder.glob("script_guard-*.json"))
    assert sorted(path.name for path in (folder / "tails").glob("*.json")) == masks


@pytest.mark.parametrize("guarded_answer, passed", [("ㄱㄱㄱ", True), ("", False), ("ab", False)])
def test_the_byte_path_probe_needs_the_permitted_letter_with_the_tail_rule(tmp_path, monkeypatch, guarded_answer,
                                                                          passed):
    """The control spells ア byte by byte; with the tail rule only an answer holding ㄱ passes, not an empty one."""
    vocabulary = [bytes([byte]) for byte in range(256)] + ["ア".encode(), "ㄱ".encode()]
    monkeypatch.setattr(probes, "read_vocabulary", lambda path: vocabulary)

    def chat(target, prompt, request, tokens):
        key = request["vllm_xargs"]["polyagent_mask_all"][0]
        with_rule = (tmp_path / "tails" / f"{key}.json").is_file()
        return {"message": {"content": guarded_answer if with_rule else "アア"}}

    monkeypatch.setattr(probes, "_chat", chat)
    target = ProbeTarget("http://engine.invalid:1", BUILD, 64, 1, "", str(tmp_path))
    assert probes.token_mask_byte_path(target).passed is passed


def test_no_markers_without_the_plugin(tmp_path):
    plan(tmp_path, {"use": "reasoning_policy", "params": {"budget": 32}})
    assert not (tmp_path / "home" / "derived" / "Tiny-Thinker" / "markers.json").exists()


def test_plan_rejects_a_marker_missing_from_the_plugin_vocabulary(tmp_path):
    reasoning = dataclasses.replace(THINKER.reasoning, open="<missing>")
    model = dataclasses.replace(THINKER, reasoning=reasoning)
    guard = {"use": "script_guard", "params": {"forbid": ["Han"], "phase": "answer"}}
    with pytest.raises(Rejected, match="launch files: reasoning marker '<missing>' is not exactly one token"):
        plan(tmp_path, guard, model=model)


def test_markers_are_written_for_the_plugin(tmp_path):
    plan(tmp_path, {"use": "script_guard", "params": {"forbid": ["Han"], "phase": "answer"}})
    markers = tmp_path / "home" / "derived" / "Tiny-Thinker" / "markers.json"
    assert json.loads(markers.read_text()) == {"open": 3, "close": 4}


# Responses.

def test_reasoning_is_returned_as_reasoning_content(engine):
    raw = {"id": "1", "choices": [{"index": 0, "message": {"content": "a", "reasoning": "think"}}], "extra": 1}
    assert engine.read_response(raw)["choices"][0]["message"] == {"content": "a", "reasoning_content": "think"}


def test_streamed_reasoning_is_returned_as_reasoning_content(engine):
    raw = {"id": "1", "choices": [{"index": 0, "delta": {"reasoning": "th"}}]}
    assert engine.read_chunk(raw)["choices"][0]["delta"] == {"reasoning_content": "th"}
