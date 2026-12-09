"""Request validation at admission. Needs the interface file, not torch."""
import json
import os
import types
import unittest

from support import MASK_DIRECTORY, MaskDirectoryCase, interface, needs_interface


def params(**extra):
    return types.SimpleNamespace(extra_args=extra or None)


@needs_interface
class ValidateParams(MaskDirectoryCase):

    def setUp(self) -> None:
        super().setUp()
        from polyagent_vllm.token_mask import TokenMask

        self.token_mask = TokenMask
        (self.mask_dir / "han.json").write_text(json.dumps([5, 6]), encoding="utf-8")

    def test_processor_implements_the_interface(self):
        self.assertTrue(issubclass(self.token_mask, interface.LogitsProcessor))

    def test_request_without_keys_needs_no_mask_directory(self):
        os.environ.pop(MASK_DIRECTORY)
        self.assertIsNone(self.token_mask.validate_params(params()))

    def test_known_mask_for_the_whole_output_is_accepted(self):
        self.assertIsNone(self.token_mask.validate_params(params(polyagent_mask_all=["han"])))

    def test_mask_id_with_a_path_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "mask ids"):
            self.token_mask.validate_params(params(polyagent_mask_all=["../han"]))

    def test_mask_ids_must_be_a_list(self):
        with self.assertRaisesRegex(ValueError, "list"):
            self.token_mask.validate_params(params(polyagent_mask_all="han"))

    def test_unknown_mask_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no mask file"):
            self.token_mask.validate_params(params(polyagent_mask_all=["kana"]))

    def test_answer_phase_without_markers_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "markers"):
            self.token_mask.validate_params(params(polyagent_mask_answer=["han"]))

    def test_answer_phase_with_markers_is_accepted(self):
        (self.mask_dir / "markers.json").write_text(json.dumps({"open": 1, "close": 2}), encoding="utf-8")
        self.assertIsNone(self.token_mask.validate_params(params(polyagent_mask_answer=["han"])))

    def test_keys_without_a_mask_directory_are_rejected(self):
        os.environ.pop(MASK_DIRECTORY)
        with self.assertRaisesRegex(ValueError, MASK_DIRECTORY):
            self.token_mask.validate_params(params(polyagent_mask_all=["han"]))

    def test_the_marker_file_is_not_a_mask(self):
        (self.mask_dir / "markers.json").write_text(json.dumps({"open": 1, "close": 2}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "mask ids"):
            self.token_mask.validate_params(params(polyagent_mask_all=["markers"]))

    def test_more_draft_tokens_than_the_scan_window_follows_are_refused(self):
        engine = types.SimpleNamespace(speculative_config=types.SimpleNamespace(num_speculative_tokens=9))
        with self.assertRaisesRegex(ValueError, "at most 8 draft tokens"):
            self.token_mask(engine, None)


if __name__ == "__main__":
    unittest.main()
