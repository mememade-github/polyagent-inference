"""The bundled model data and example profiles."""
import json

import pytest

from polyagent_inference import cli
from polyagent_inference.api.server import LISTEN_BACKLOG
from polyagent_inference.models.spec import DATA_DIR, Trait, load_model
from polyagent_inference.profiles.schema import EXAMPLES_DIR, load_profile
from tiny_tokenizer import CLOSE, OPEN, write_tiktoken

PROFILE = "qwen4-rtx5090-chat"
DEDICATED = "qwen4-rtx5090-dedicated-chat"
DEDICATED_MTP = "qwen4-rtx5090-dedicated-mtp-chat"
VISION = "qwen4-rtx5090-dedicated-vision-chat"


@pytest.mark.parametrize("path", sorted(DATA_DIR.glob("*.json")), ids=lambda path: path.stem)
def test_each_bundled_model_file_loads_with_its_repositories_and_files_checked(path):
    assert load_model(path.stem).artifacts


def test_qwen4_has_reasoning_markers_and_a_prediction_head():
    assert {Trait.REASONING_MARKERS, Trait.MTP_HEAD} <= load_model("qwen4-35b-a3b").traits


def test_qwen4_checkpoint_is_a_folder():
    assert load_model("qwen4-35b-a3b").artifact("nvfp4-w4a16").file == ""


def test_example_profile_serves_the_target():
    profile = load_profile(PROFILE)
    assert (profile.serving, profile.hardware["gpus"]) == ({"context_tokens": 32768, "parallel": 16}, 1)


def plan_of(profile: str, tmp_path, capsys) -> tuple[int, dict]:
    """A bundled profile planned on its release, with only the tokenizer files of the checkpoint present."""
    folder = tmp_path / "models" / "Qwen4-35B-A3B-NVFP4-W4A16-vllm"
    write_tiktoken(folder, [b"a", "中".encode("utf-8")], {2: OPEN, 3: CLOSE})
    status = cli.main(["--home", str(tmp_path), "plan", profile])
    return status, json.loads(capsys.readouterr().out)


@pytest.fixture
def planned(tmp_path, capsys):
    return plan_of(PROFILE, tmp_path, capsys)


@pytest.mark.parametrize("profile", [PROFILE, DEDICATED, DEDICATED_MTP])
def test_each_qwen4_profile_plans_on_its_release(profile, tmp_path, capsys):
    assert plan_of(profile, tmp_path, capsys)[0] == cli.SUCCESS


def setting(arguments: list[str], flag: str) -> str:
    return arguments[arguments.index(flag) + 1]


@pytest.mark.parametrize("profile, sequences, utilization", [
    (PROFILE, "16", "0.818"), (DEDICATED, "48", "0.925"), (DEDICATED_MTP, "12", "0.912"), (VISION, "40", "0.925")])
def test_each_qwen4_profile_launches_its_sequences_and_memory(profile, sequences, utilization, tmp_path, capsys):
    arguments = plan_of(profile, tmp_path, capsys)[1]["launch"]["arguments"]
    assert (setting(arguments, "--max-num-seqs"), setting(arguments, "--gpu-memory-utilization")) == (
        sequences, utilization)


def test_only_the_mtp_profile_speculates(tmp_path, capsys):
    speculating = [profile for profile in (PROFILE, DEDICATED, DEDICATED_MTP)
                   if "--speculative-config" in plan_of(profile, tmp_path, capsys)[1]["launch"]["arguments"]]
    assert speculating == [DEDICATED_MTP]


def test_mtp_profile_drafts_one_token(tmp_path, capsys):
    arguments = plan_of(DEDICATED_MTP, tmp_path, capsys)[1]["launch"]["arguments"]
    assert json.loads(setting(arguments, "--speculative-config")) == {"method": "mtp", "num_speculative_tokens": 1}


def test_vision_profile_admits_two_requests_with_images_at_once(tmp_path, capsys):
    assert plan_of(VISION, tmp_path, capsys)[1]["image_input"]["in_flight"] == 1


def test_profiles_differ_only_in_name_memory_sequences_and_speculation():
    def common(name: str) -> dict:
        profile = json.loads((EXAMPLES_DIR / f"{name}.json").read_text(encoding="utf-8"))
        profile["techniques"] = [entry for entry in profile["techniques"] if entry["use"] != "speculative_decoding"]
        del profile["name"], profile["hardware"]["gpu_memory_gb"], profile["serving"]["parallel"]
        return profile

    assert common(PROFILE) == common(DEDICATED) == common(DEDICATED_MTP)


def test_example_profile_launches_the_qwen4_family_settings(planned):
    arguments = planned[1]["launch"]["arguments"]
    assert {"--trust-remote-code", "--language-model-only", "--attention-config.indexer_kv_dtype"} <= set(arguments)


def test_example_profile_masks_the_answer_through_the_plugin(planned):
    assert planned[1]["techniques"]["script_guard"]["menu"][0]["via"] == "plugin:token_mask"


def test_allow_list_guard_has_no_grammar_fallback(planned):
    assert [entry["realization"] for entry in planned[1]["techniques"]["script_guard"]["menu"]] == ["token_mask"]


def test_reasoning_budget_goes_to_the_engine_field(planned):
    assert planned[1]["techniques"]["reasoning_policy"]["menu"][0]["via"] == "thinking_token_budget"


def test_plan_prints_mounts_as_docker_will_bind_them(planned, tmp_path):
    folder = "Qwen4-35B-A3B-NVFP4-W4A16-vllm"
    assert planned[1]["launch"]["mounts"][0] == f"{tmp_path}/models/{folder}:/models/{folder}:ro"


def test_caller_field_limits_name_no_internal_field_list(planned):
    assert "fields" not in planned[1]["caller_fields"]["temperature"][0]["limits"]


def test_caller_fields_name_the_declaration_variant(planned):
    assert planned[1]["caller_fields"]["response_format"][0]["via"] == "response_format [enable_in_reasoning unset]"


def test_example_profile_pins_the_image_by_digest(planned):
    assert "@sha256:" in planned[1]["launch"]["image"]


def test_gateway_backlog_covers_every_bundled_profile():
    profiles = [json.loads(path.read_text(encoding="utf-8")) for path in EXAMPLES_DIR.glob("*.json")]
    parallel = [profile["serving"]["parallel"] for profile in profiles]
    assert LISTEN_BACKLOG >= max(parallel)
