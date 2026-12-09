"""These tests run with unittest, PyYAML and the standard library (no torch)."""
from pathlib import Path
import tempfile
import unittest

from gpt2_precision.cli import make_parser, overrides_from
from gpt2_precision.config import TrainConfig, load_config
from gpt2_precision.formats import QuantSpec, canonical_format, resolve_format
from gpt2_precision.windows import evaluation_windows


class WindowTests(unittest.TestCase):
    def test_every_target_exactly_once_for_all_small_lengths(self):
        for length in range(1, 17):
            for stride in range(1, length + 1):
                for tokens in range(2, 80):
                    windows = list(evaluation_windows(tokens, length, stride))
                    scored = [token for window in windows for token in window.targets]
                    self.assertEqual(scored, list(range(1, tokens)))
                    for w in windows:
                        self.assertTrue(0 <= w.start < w.end < tokens)
                        self.assertLessEqual(w.end - w.start, length)
                        self.assertTrue(0 <= w.ignore < w.end - w.start)

    def test_context_precedes_scored_tokens(self):
        for window in evaluation_windows(100, 12, 4):
            self.assertLess(window.start, min(window.targets))
            if window.start:
                self.assertGreaterEqual(min(window.targets) - window.start, 12 - 4 + 1)

    def test_invalid_windows(self):
        for args in ((1, 8, 4), (12, 8, 9), (12, 8, 0)):
            with self.assertRaises(ValueError):
                list(evaluation_windows(*args))


class ConfigTests(unittest.TestCase):
    def test_all_presets(self):
        root = Path(__file__).resolve().parents[1]
        for path in (root / "configs").glob("*.yaml"):
            with self.subTest(path=path):
                config = load_config(path)
                self.assertLessEqual(config.eval_stride, config.context_length)

    def test_aliases_and_invalid_quantization(self):
        self.assertEqual(canonical_format("M5M2"), "fp8_e5m2")
        self.assertEqual(canonical_format("block_fp8_m5m2"), "block_fp8_e5m2")
        for block in (0, -1, 1.2, True):
            with self.assertRaises(ValueError):
                QuantSpec("fp32", block)

    def test_validation_rejects_inconsistent_settings(self):
        for kwargs in ({"compute": "fp8"}, {"context_length": 1025}, {"eval_stride": 513},
                       {"synthetic": True}, {"model": "tiny"}, {"lr": float("nan")},
                       {"max_eval_tokens": 1}, {"grad_accum_steps": 0}, {"quantize_embeddings": "false"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TrainConfig(**kwargs).validate()

    def test_unknown_config_key_and_cli_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text("weigth_format: fp16\n")
            with self.assertRaisesRegex(ValueError, "Unknown config"):
                load_config(path)
        args = make_parser().parse_args(["train", "--weight-format", "M5M2", "--no-quantize-embeddings",
                                         "--compute", "amp_fp16", "--grad-accum-steps", "16"])
        config = load_config(overrides=overrides_from(args))
        self.assertEqual(config.weight_format, "fp8_e5m2")
        self.assertFalse(config.quantize_embeddings)
        self.assertEqual(config.grad_accum_steps, 16)

    def test_layer_formats_resolve_in_order_with_default(self):
        rules = {"transformer.h.0.*": "fp16", "transformer.h.*.mlp.*": "block_int8"}
        self.assertEqual(resolve_format("transformer.h.0.mlp.c_fc.weight", "fp32", rules), "fp16")
        self.assertEqual(resolve_format("transformer.h.1.mlp.c_fc.weight", "fp32", rules), "block_int8")
        self.assertEqual(resolve_format("transformer.h.1.attn.c_attn.weight", "fp32", rules), "fp32")
        self.assertEqual(resolve_format("transformer.h.10.mlp.c_fc.weight", "fp32", {"transformer.h.1.*": "fp16"}),
                         "fp32")

    def test_layer_formats_validation_and_yaml(self):
        self.assertEqual(TrainConfig().validate().layer_formats, {})
        config = TrainConfig(layer_formats={"transformer.h.*": "M5M2"}).validate()
        self.assertEqual(config.layer_formats, {"transformer.h.*": "fp8_e5m2"})
        for rules in ({"transformer.h.*": "fp4"}, {"transformer.h.*": 8}, ["fp16"], None):
            with self.subTest(rules=rules), self.assertRaises(ValueError):
                TrainConfig(layer_formats=rules).validate()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mixed.yaml"
            path.write_text("layer_formats:\n  transformer.wte.weight: fp16\n  '*': block_int8\n")
            self.assertEqual(list(load_config(path).layer_formats), ["transformer.wte.weight", "*"])

    def test_layer_formats_has_no_cli_flag(self):
        args = make_parser().parse_args(["train"])
        self.assertFalse(hasattr(args, "layer_formats"))
        self.assertNotIn("layer_formats", overrides_from(args))


if __name__ == "__main__":
    unittest.main()
