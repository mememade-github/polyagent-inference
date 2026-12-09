"""Check that the package imports and reports the version declared in pyproject.toml."""
import re
from pathlib import Path

import polyagent_inference


def test_version_matches_pyproject():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    declared = re.search(r'^version = "([^"]+)"$', pyproject.read_text(encoding="utf-8"), re.MULTILINE)
    assert polyagent_inference.__version__ == declared.group(1) == "0.0.0"
