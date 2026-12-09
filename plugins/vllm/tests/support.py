"""Load vLLM's logits processor interface from a source tree, without the rest of vLLM. Standard library only.

Set VLLM_SOURCE to the folder that holds the `vllm` package (a checkout, extracted files, or the installed
package's parent folder) at the release under test. Without it every test is skipped. The tensor tests also
need torch and are skipped without it.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

INTERFACE = "vllm/v1/worker/gpu/sample/logits_processor/interface.py"
PACKAGE = "vllm.v1.worker.gpu.sample.logits_processor"
MASK_DIRECTORY = "POLYAGENT_MASK_DIR"


def _source() -> Path | None:
    configured = os.environ.get("VLLM_SOURCE")
    return Path(configured) if configured and (Path(configured) / INTERFACE).is_file() else None


def _load_interface(source: Path) -> types.ModuleType:
    if PACKAGE in sys.modules:
        return sys.modules[PACKAGE]
    spec = importlib.util.spec_from_file_location(f"{PACKAGE}.interface", source / INTERFACE)
    interface = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = interface          # its dataclasses look their module up while it executes
    spec.loader.exec_module(interface)
    parents = PACKAGE.split(".")
    for depth in range(1, len(parents)):
        sys.modules.setdefault(".".join(parents[:depth]), types.ModuleType(".".join(parents[:depth])))
    sys.modules[PACKAGE] = interface
    return interface


SOURCE = _source()
needs_interface = unittest.skipUnless(SOURCE, "VLLM_SOURCE does not hold the logits processor interface")
interface = _load_interface(SOURCE) if SOURCE else None


class MaskDirectoryCase(unittest.TestCase):
    """A temporary mask directory, named by the processor's environment variable for the test's duration."""

    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.mask_dir = Path(self._folder.name)
        self._previous = os.environ.get(MASK_DIRECTORY)
        os.environ[MASK_DIRECTORY] = str(self.mask_dir)

    def tearDown(self) -> None:
        os.environ.pop(MASK_DIRECTORY, None)
        os.environ.update({MASK_DIRECTORY: self._previous} if self._previous else {})
        self._folder.cleanup()
