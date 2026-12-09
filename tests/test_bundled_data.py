"""The bundled Qwen4 model data and example profile."""
import json

import pytest

from polyagent_inference import cli
from polyagent_inference.models.spec import Trait, load_model
from polyagent_inference.profiles.schema import EXAMPLES_DIR, load_profile
from tiny_tokenizer import CLOSE, OPEN, write_tiktoken

PROFILE = "qwen4-rtx5090-chat"


def test_qwen4_has_reasoning_markers_and_a_prediction_head():
    assert {Trait.REASONING_MARKERS, Trait.MTP_HEAD} <= load_model("qwen4-35b-a3b").traits


def test_qwen4_checkpoint_is_a_folder():
    assert load_model("qwen4-35b-a3b").artifact("nvfp4-w4a16").file == ""


def test_example_profile_serves_the_target():
    profile = load_profile(PROFILE)
    assert (profile.serving, profile.hardware["gpus"]) == ({"context_tokens": 32768, "parallel": 8}, 1)


@pytest.fixture
def planned(tmp_path, capsys):
    """The bundled profile planned on its release, with only the tokenizer files of the checkpoint present."""
    folder = tmp_path / "models" / "Qwen4-35B-A3B-NVFP4-W4A16-vllm"
    write_tiktoken(folder, [b"a", "中".encode("utf-8")], {2: OPEN, 3: CLOSE})
    status = cli.main(["--home", str(tmp_path), "plan", PROFILE])
    return status, json.loads(capsys.readouterr().out)


def test_example_profile_plans_on_its_release(planned):
    assert planned[0] == cli.SUCCESS


def test_example_profile_launches_the_qwen4_family_settings(planned):
    arguments = planned[1]["launch"]["arguments"]
    assert {"--trust-remote-code", "--language-model-only", "--attention-config.indexer_kv_dtype"} <= set(arguments)


def test_example_profile_masks_the_answer_through_the_plugin(planned):
    assert planned[1]["techniques"]["script_guard"]["menu"][0]["via"] == "plugin:token_mask"


def test_example_profile_falls_back_to_a_gbnf_grammar(planned):
    menu = planned[1]["techniques"]["script_guard"]["menu"]
    assert (menu[1]["realization"], menu[1]["via"]) == ("grammar", "structured_outputs [enable_in_reasoning unset]")


def test_plan_prints_mounts_as_docker_will_bind_them(planned, tmp_path):
    folder = "Qwen4-35B-A3B-NVFP4-W4A16-vllm"
    assert planned[1]["launch"]["mounts"][0] == f"{tmp_path}/models/{folder}:/models/{folder}:ro"


def test_caller_field_limits_name_no_internal_field_list(planned):
    assert "fields" not in planned[1]["caller_fields"]["temperature"][0]["limits"]


def test_caller_fields_name_the_declaration_variant(planned):
    assert planned[1]["caller_fields"]["response_format"][0]["via"] == "response_format [enable_in_reasoning unset]"


def test_example_profile_pins_the_image_by_digest(planned):
    assert "@sha256:" in planned[1]["launch"]["image"]
