"""The SGLang adapter at release 1.0.0: launch, identify, lowerings, the logit_bias entry limit, refusals."""
import dataclasses
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from fake_engine import MODEL
from polyagent_inference import cli
from polyagent_inference.core.engine import ChatRequest, Unsupported
from polyagent_inference.core.plan import RequestRejected
from polyagent_inference.core.primitives import (ArtifactRef, Constraint, Phase, Sampling, TokenBias, TokenMask,
                                                 Weights)
from polyagent_inference.core.technique import Guarantee
from polyagent_inference.engines.probe import ProbeTarget
from polyagent_inference.engines.sglang import probes, v1_0_0
from polyagent_inference.engines.sglang.adapter import SGLang
from tiny_tokenizer import write_tokenizer_json

PROFILE = "example-sglang-chat"
REQUEST = ChatRequest("m", ({"role": "user", "content": "hi"},))
LIMIT = v1_0_0.MAX_BIAS_ENTRIES


@pytest.fixture
def engine():
    return SGLang("1.0.0")


def mask_of(tmp_path, ids) -> TokenMask:
    path = tmp_path / "mask.json"
    path.write_text(json.dumps(list(ids)), encoding="utf-8")
    return TokenMask((ArtifactRef("mask", str(path)),), Phase.ALL)


# Launch: the example profile planned with a two-token vocabulary (the mask then holds one id).

@pytest.fixture
def arguments(tmp_path, capsys):
    write_tokenizer_json(tmp_path / "models" / "Qwen2.5-0.5B-Instruct", ["a", "中"], [], decoder={})
    assert cli.main(["--home", str(tmp_path), "plan", PROFILE]) == cli.SUCCESS
    return json.loads(capsys.readouterr().out)["launch"]["arguments"]


def setting(arguments: list[str], flag: str) -> str:
    return arguments[arguments.index(flag) + 1]


def test_example_launches_the_server_module(arguments):
    assert arguments[:3] == ["python3", "-m", "sglang.launch_server"]


@pytest.mark.parametrize("flag, value", [
    ("--model-path", "/models/Qwen2.5-0.5B-Instruct"), ("--context-length", "4096"),
    ("--max-running-requests", "4"), ("--mem-fraction-static", "0.198")])
def test_example_launch_setting(arguments, flag, value):
    assert setting(arguments, flag) == value


def test_launch_without_gpus_is_refused(engine):
    with pytest.raises(ValueError, match="GPU launches only"):
        engine.launch_spec(MODEL, None, [], {"gpus": 0})


def test_budget_within_the_memory_outside_the_fraction_is_refused(engine):
    hardware = {"gpus": 1, "gpu_memory_gb": v1_0_0.MEMORY_OUTSIDE_FRACTION_GB, "gpu_total_gb": 31.8}
    with pytest.raises(ValueError, match="must exceed"):
        engine.launch_spec(MODEL, None, [], hardware)


# Identify: the version in GET /server_info.

class ServerInfo(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"version": "1.0.0", "context_length": 4096}).encode("utf-8")
        self.send_response(200 if self.path == "/server_info" else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def engine_url():
    running = ThreadingHTTPServer(("127.0.0.1", 0), ServerInfo)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{running.server_address[1]}"
    running.shutdown()


def test_identify_reads_the_server_info_version(engine, engine_url):
    assert engine.identify(engine_url) == "1.0.0"


# Lowerings.

def test_sampling_fields_are_sent_by_name(engine):
    lowering = engine.resolve(Sampling((("top_k", 20), ("seed", 7))), MODEL, None)
    assert engine.build_request(REQUEST, [lowering])["top_k"] == 20


def test_json_schema_goes_into_response_format(engine):
    lowering = engine.resolve(Constraint("json_schema", {"type": "object"}, Phase.ALL), MODEL, Guarantee.HARD)
    assert engine.build_request(REQUEST, [lowering])["response_format"]["type"] == "json_schema"


def test_mask_becomes_logit_bias_at_the_mask_value(engine, tmp_path):
    lowering = engine.resolve(mask_of(tmp_path, [7]), MODEL, Guarantee.HARD)
    assert engine.build_request(REQUEST, [lowering])["logit_bias"] == {"7": v1_0_0.MASK_BIAS}


def test_mask_entry_overrides_a_bias(engine, tmp_path):
    bias = engine.resolve(TokenBias(((7, 3.0), (9, -2.0))), MODEL, None)
    mask = engine.resolve(mask_of(tmp_path, [7]), MODEL, Guarantee.HARD)
    assert engine.build_request(REQUEST, [mask, bias])["logit_bias"] == {"7": v1_0_0.MASK_BIAS, "9": -2.0}


# The entry limit: one entry more is refused before anything is sent.

def test_mask_over_the_limit_is_unsupported(engine, tmp_path):
    assert isinstance(engine.resolve(mask_of(tmp_path, range(LIMIT + 1)), MODEL, Guarantee.HARD), Unsupported)


def test_bias_over_the_limit_is_unsupported(engine):
    bias = TokenBias(tuple((token, 1.0) for token in range(LIMIT + 1)))
    assert isinstance(engine.resolve(bias, MODEL, None), Unsupported)


def test_merged_field_over_the_limit_is_refused(engine, tmp_path):
    mask = engine.resolve(mask_of(tmp_path, range(LIMIT)), MODEL, Guarantee.HARD)
    bias = engine.resolve(TokenBias(((LIMIT, 1.0),)), MODEL, None)
    with pytest.raises(RequestRejected, match=f"{LIMIT + 1} entries, at most {LIMIT}"):
        engine.build_request(REQUEST, [mask, bias])


# Refusals with readable reasons.

def test_grammar_constraint_names_why_it_is_not_declared(engine):
    grammar = Constraint("grammar", "root ::= x", Phase.ALL, "gbnf")
    assert "XGrammar" in engine.resolve(grammar, MODEL, Guarantee.HARD).reasons[0]


def test_json_object_constraint_is_unsupported(engine):
    assert isinstance(engine.resolve(Constraint("json_object", None, Phase.ALL), MODEL, Guarantee.HARD), Unsupported)


def test_weights_of_another_family_are_unsupported(engine):
    qwen4 = dataclasses.replace(MODEL, family="qwen4")
    assert isinstance(engine.resolve(Weights("safetensors", "Qwen4"), qwen4, None), Unsupported)


def test_weights_of_the_qwen2_family_resolve(engine):
    qwen2 = dataclasses.replace(MODEL, family="qwen2")
    assert engine.resolve(Weights("safetensors", "Qwen2.5-0.5B-Instruct"), qwen2, None).capability.via == "--model-path"


def test_answer_phase_mask_is_unsupported(engine, tmp_path):
    mask = TokenMask(mask_of(tmp_path, [7]).masks, Phase.ANSWER)
    assert engine.resolve(mask, MODEL, Guarantee.HARD).reasons == ("logit_bias: phase answer not available",)


def test_numeric_bias_does_not_meet_a_hard_need(engine):
    assert isinstance(engine.resolve(TokenBias(((1, -100.0),)), MODEL, Guarantee.HARD), Unsupported)


# The token_mask probe reads the first choice's list of `sglext.output_ids` (observed shape on 1.0.0).

def test_token_mask_probe_reads_the_first_choice_ids(monkeypatch):
    answer = {"sglext": {"output_ids": [[9707, 0, 2585]]}}
    monkeypatch.setattr(probes, "post_json", lambda target, path, body: answer)
    target = ProbeTarget("http://engine.invalid", "1.0.0", 4096, 4, "Qwen2.5-0.5B-Instruct", "")
    assert probes._generated_ids(target, {}) == [9707, 0, 2585]


def test_a_developer_message_is_sent_as_system_on_this_release(engine):
    assert engine.renders_developer() is False
