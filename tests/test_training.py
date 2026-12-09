from dataclasses import replace
import json
import math
import types

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from gpt2_precision.cli import main
from gpt2_precision.config import TrainConfig
from gpt2_precision.data import TokenWindows, prepare_data
from gpt2_precision.engine import (configure_runtime, evaluate, evaluate_run, learning_rate,
                                    load_checkpoint, train, train_epoch)
from gpt2_precision.model import GPT2, ModelConfig


def config_for(path, **kwargs):
    cfg = TrainConfig(model="tiny", init="random", synthetic=True, context_length=8,
        eval_stride=4, synthetic_train_tokens=39, synthetic_eval_tokens=19,
        epochs=3, batch_size=2, eval_batch_size=2, grad_accum_steps=2,
        warmup_steps=0, lr=0.001, min_lr=0.0001, device="cpu", deterministic=True,
        output=str(path), log_every=100)
    return replace(cfg, **kwargs).validate()


def test_window_labels_shift_once_mask_overlap_and_keep_tail():
    data = np.arange(23, dtype=np.uint32)
    for stride in (None, 1, 3, 8):
        dataset = TokenWindows(data, 8, eval_stride=stride)
        targets = []
        for x, labels in dataset:
            active = labels != -100
            assert torch.equal(labels[active], x[active] + 1)
            targets += labels[active].tolist()
        assert targets == list(range(1, 23))


def test_perplexity_and_accuracy_use_scored_tokens(tmp_path):
    class Uniform(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(*x.shape, 11, device=x.device)
    cfg = config_for(tmp_path)
    data = np.arange(19, dtype=np.uint32) % 11
    loader = DataLoader(TokenWindows(data, 8, eval_stride=3), batch_size=2)
    result = evaluate(Uniform(), loader, cfg, torch.device("cpu"))
    assert result["target_tokens"] == 18
    assert result["loss"] == pytest.approx(math.log(11), rel=1e-6)
    assert result["perplexity"] == pytest.approx(11, rel=1e-6)
    assert result["token_accuracy"] == pytest.approx(100 / 18)


def test_accumulation_matches_large_batch_with_partial_tail(tmp_path):
    cfg = config_for(tmp_path, batch_size=2, grad_accum_steps=3, grad_clip=0, dropout=0)
    mcfg = ModelConfig(vocab_size=32, n_positions=8, n_layer=1, n_head=2, n_embd=16, dropout=0)
    a, b = GPT2(mcfg), GPT2(mcfg)
    b.load_state_dict(a.state_dict())
    dataset = TokenWindows(np.arange(18, dtype=np.uint32), 4)
    for model, batch, accumulation in ((a, 2, 3), (b, 5, 1)):
        local = replace(cfg, batch_size=batch, grad_accum_steps=accumulation)
        opt = torch.optim.SGD(model.parameters(), lr=cfg.lr)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        metrics, _ = train_epoch(model, DataLoader(dataset, batch_size=batch, shuffle=False),
                          local, torch.device("cpu"), opt, scaler, 0, 1)
        assert metrics["target_tokens"] == 17
    for first, second in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(first.grad, second.grad, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(first, second, atol=1e-7, rtol=1e-6)


def test_resume_matches_uninterrupted_training(tmp_path):
    full = config_for(tmp_path / "full", weight_format="block_fp8_e4m3")
    train(full)
    interrupted = replace(full, output=str(tmp_path / "resumed"))
    assert train(interrupted, stop_after_epochs=1)["status"] == "paused"
    train(interrupted, resume=tmp_path / "resumed" / "last.pt")
    a = load_checkpoint(tmp_path / "full" / "last.pt")
    b = load_checkpoint(tmp_path / "resumed" / "last.pt")
    for name, tensor in a["model"].items():
        torch.testing.assert_close(tensor, b["model"][name], rtol=0, atol=0)
    assert a["best_epoch"] == b["best_epoch"]
    assert [r["train_loss"] for r in a["history"]] == [r["train_loss"] for r in b["history"]]


def test_complete_run_reports_test_and_packed_matches(tmp_path):
    cfg = config_for(tmp_path / "run", epochs=1, weight_format="block_fp8_e5m2")
    result = train(cfg)
    assert result["status"] == "complete"
    assert result["data_kind"] == "synthetic"
    assert result["test"]["target_tokens"] == 18
    assert 0 <= result["test"]["token_accuracy"] <= 100
    restored = evaluate_run(checkpoint_path=tmp_path / "run" / "weights.packed.pt", packed=True)
    assert restored["metrics"]["loss"] == result["test"]["loss"]
    assert restored["metrics"]["token_accuracy"] == result["test"]["token_accuracy"]
    assert (tmp_path / "run" / "history.csv").exists()
    with pytest.raises(FileExistsError):
        train(cfg)
    with pytest.raises(ValueError, match="fixed format"):
        evaluate_run(checkpoint_path=tmp_path / "run" / "weights.packed.pt", packed=True,
                     overrides={"weight_format": "fp16"})


def test_resume_rejects_schedule_or_precision_change(tmp_path):
    cfg = config_for(tmp_path)
    train(cfg, stop_after_epochs=1)
    for changes in ({"epochs": 4}, {"weight_format": "fp16"}, {"grad_accum_steps": 1}):
        with pytest.raises(ValueError, match="schedule"):
            train(replace(cfg, **changes), resume=tmp_path / "last.pt")


def test_mixed_run_keeps_layer_formats_through_resume_and_evaluation(tmp_path):
    rules = {"transformer.wte.weight": "block_int8", "transformer.h.0.*": "fp16"}
    cfg = config_for(tmp_path, weight_format="block_fp8_e4m3", layer_formats=rules)
    train(cfg, stop_after_epochs=1)
    with pytest.raises(ValueError, match="schedule"):
        train(replace(cfg, layer_formats={}), resume=tmp_path / "last.pt")
    result = train(cfg, resume=tmp_path / "last.pt")
    assert result["layer_formats"] == rules
    master = evaluate_run(checkpoint_path=tmp_path / "best.pt")
    packed = evaluate_run(checkpoint_path=tmp_path / "weights.packed.pt", packed=True)
    assert master["layer_formats"] == packed["layer_formats"] == rules
    assert master["metrics"]["loss"] == result["test"]["loss"]
    assert packed["metrics"]["loss"] == result["test"]["loss"]
    with pytest.raises(ValueError, match="fixed format"):
        evaluate_run(checkpoint_path=tmp_path / "weights.packed.pt", packed=True,
                     overrides={"layer_formats": {}})


def test_resume_accepts_checkpoint_saved_before_layer_formats(tmp_path):
    cfg = config_for(tmp_path)
    train(cfg, stop_after_epochs=1)
    for name in ("last.pt", "best.pt"):
        saved = load_checkpoint(tmp_path / name)
        del saved["config"]["layer_formats"]
        torch.save(saved, tmp_path / name)
    assert train(cfg, resume=tmp_path / "last.pt")["status"] == "complete"


def test_cli_sweep_writes_metrics_for_every_format(tmp_path):
    main(["sweep", "--model", "tiny", "--init", "random", "--synthetic", "--device", "cpu",
          "--context-length", "8", "--eval-stride", "4", "--synthetic-train-tokens", "19",
          "--synthetic-eval-tokens", "11", "--epochs", "1", "--warmup-steps", "0",
          "--batch-size", "2", "--grad-accum-steps", "2", "--formats", "fp32", "fp16",
          "--output", str(tmp_path / "sweep")])
    rows = json.loads((tmp_path / "sweep" / "comparison.json").read_text())
    assert {r["weight_format"] for r in rows} == {"fp32", "fp16"}
    assert all(r["data_kind"] == "synthetic" and r["test_target_tokens"] == 10 for r in rows)


def test_cpu_fp16_amp_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="requires CUDA"):
        configure_runtime(config_for(tmp_path, compute="amp_fp16"), torch.device("cpu"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("device", ["auto", "cuda", "cuda:0"])
@pytest.mark.parametrize("compute", ["fp32", "amp_fp16", "amp_bf16"])
def test_cuda_training_run(tmp_path, device, compute):
    rules = {"transformer.wte.weight": "bf16", "transformer.h.0.*": "block_fp6_e2m3"}
    result = train(config_for(tmp_path, device=device, compute=compute, deterministic=False, epochs=1,
                              weight_format="block_fp4_e2m1", layer_formats=rules))
    assert result["status"] == "complete" and result["peak_cuda_allocated_bytes"] > 0


def test_schedule_endpoints_and_short_run_warmup(tmp_path):
    cfg = config_for(tmp_path, warmup_steps=2)
    assert learning_rate(cfg, 0, 10) == pytest.approx(cfg.lr / 2)
    assert learning_rate(cfg, 1, 10) == pytest.approx(cfg.lr)
    assert learning_rate(cfg, 9, 10) == pytest.approx(cfg.min_lr)
    assert learning_rate(cfg, 0, 1) == pytest.approx(cfg.lr)


def test_local_data_cache_and_content_change(tmp_path, monkeypatch):
    class Tokenizer:
        eos_token_id = 50256
        init_kwargs = {}
        def __len__(self):
            return 50257
        def encode(self, text, **kwargs):
            return [ord(c) for c in text]
    class Auto:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return Tokenizer()
    monkeypatch.setitem(__import__("sys").modules, "transformers", types.SimpleNamespace(AutoTokenizer=Auto))
    texts = tmp_path / "texts"
    texts.mkdir()
    for name in ("train", "validation", "test"):
        (texts / f"{name}.txt").write_bytes(b"abc\ndef\n")  # no Windows newline translation
    cfg = TrainConfig(local_data_dir=str(texts), cache_dir=str(tmp_path / "cache"))
    arrays, first = prepare_data(cfg)
    assert list(arrays["test"]) == [ord(c) for c in "abc\ndef\n"]
    _, cached = prepare_data(cfg)
    assert first["used"] == cached["used"]
    (texts / "train.txt").write_text("xyz", encoding="utf-8")
    _, changed = prepare_data(cfg)
    assert changed["used"]["train"] != first["used"]["train"]
    assert changed["used"]["test"] == first["used"]["test"]
