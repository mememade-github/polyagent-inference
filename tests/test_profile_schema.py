"""The profile schema checks the types of `hardware` values."""
import pytest

from polyagent_inference.profiles.schema import profile_from_dict

BASE = {"name": "p", "model": "m", "checkpoint": "c", "engine": {"name": "e", "release": "r", "image": "i"},
        "serving": {"context_tokens": 1, "parallel": 1}}


def profile_with(hardware: dict):
    return profile_from_dict({**BASE, "hardware": hardware})


def test_gpus_is_a_whole_number():
    with pytest.raises(ValueError, match="hardware.gpus must be a whole number"):
        profile_with({"gpus": True})


def test_amounts_are_positive_numbers():
    with pytest.raises(ValueError, match="hardware.memory_gb must be a positive number"):
        profile_with({"memory_gb": "64"})


def test_a_gpu_budget_names_the_card_size():
    with pytest.raises(ValueError, match="go together"):
        profile_with({"gpus": 1, "gpu_memory_gb": 27.0})


def test_a_gpu_budget_fits_the_card():
    with pytest.raises(ValueError, match="at most"):
        profile_with({"gpus": 1, "gpu_memory_gb": 33, "gpu_total_gb": 32})


def test_valid_hardware_is_kept():
    assert profile_with({"gpus": 1, "cpus": 8, "gpu_memory_gb": 27.0, "gpu_total_gb": 31.8}).hardware["cpus"] == 8


def test_amounts_are_finite():
    with pytest.raises(ValueError, match="hardware.memory_gb must be a positive number"):
        profile_with({"memory_gb": float("inf")})


def test_a_huge_whole_number_is_an_amount():
    assert profile_with({"memory_gb": 2 ** 1024}).hardware["memory_gb"] == 2 ** 1024


def test_a_name_whose_container_name_exceeds_a_host_name_label_is_refused():
    with pytest.raises(ValueError, match=r"has 64 characters; a host name label takes at most 63"):
        profile_from_dict({**BASE, "name": "n" * 44})


def test_a_name_whose_container_name_fits_a_host_name_label_is_kept():
    assert profile_from_dict({**BASE, "name": "n" * 43}).container_name() == "polyagent-inference-" + "n" * 43
