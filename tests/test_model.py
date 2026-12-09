from dataclasses import replace

import pytest
import torch

from gpt2_precision.config import TrainConfig
from gpt2_precision.export import export_packed, load_packed
from gpt2_precision.formats import FORMATS, QuantSpec
from gpt2_precision.model import GPT2, ModelConfig, copy_hf_weights


def tiny_model(fmt="fp32", *, embeddings=True):
    return GPT2(ModelConfig(vocab_size=32, n_positions=16, n_layer=2, n_head=2,
                             n_embd=16, dropout=0), QuantSpec(fmt), quantize_embeddings=embeddings)


@pytest.mark.parametrize("fmt", FORMATS)
def test_master_weight_updates_and_tied_gradient(fmt):
    model = tiny_model(fmt)
    assert model.lm_head.weight is model.transformer.wte.weight
    assert len(list(model.parameters())) < len(list(model.named_parameters(remove_duplicate=False)))
    before = model.transformer.h[0].attn.c_attn.weight.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    logits = model(torch.tensor([[1, 3, 4, 8], [4, 2, 8, 7]]))
    torch.nn.functional.cross_entropy(logits.reshape(-1, 32), torch.tensor([3, 4, 8, 2, 2, 8, 7, 1])).backward()
    assert model.transformer.wte.weight.grad is model.lm_head.weight.grad
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(p.dtype == torch.float32 for p in model.parameters())
    opt.step()
    assert not torch.equal(before, model.transformer.h[0].attn.c_attn.weight)


@pytest.mark.parametrize("fmt", FORMATS)
def test_attention_is_causal(fmt):
    model = tiny_model(fmt).eval()
    first = torch.tensor([[1, 2, 3, 4, 5]])
    second = torch.tensor([[1, 2, 9, 8, 7]])
    with torch.no_grad():
        torch.testing.assert_close(model(first)[:, :2], model(second)[:, :2], atol=0, rtol=0)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("embeddings", [True, False])
def test_export_matches_inference_and_stores_tied_head_once(tmp_path, fmt, embeddings):
    model = tiny_model(fmt, embeddings=embeddings).eval()
    config = TrainConfig(model="tiny", init="random", weight_format=fmt,
                         context_length=8, eval_stride=4, quantize_embeddings=embeddings).validate()
    x = torch.tensor([[1, 3, 4, 8]])
    with torch.no_grad():
        expected = model(x)
    stats = export_packed(model, config, tmp_path / "packed.pt")
    restored, saved, artifact = load_packed(tmp_path / "packed.pt")
    assert artifact["aliases"]["lm_head.weight"] == "transformer.wte.weight"
    assert "lm_head.weight" not in artifact["weights"]
    assert restored.transformer.wte.weight is restored.lm_head.weight
    assert restored.spec.name == "fp32"
    assert saved.weight_format == fmt
    assert stats["fp32_unique_parameter_bytes"] == sum(p.numel() * 4 for p in model.parameters())
    with torch.no_grad():
        torch.testing.assert_close(restored(x), expected, atol=0, rtol=0)


def test_hugging_face_fp32_logits_parity_without_downloads():
    from transformers import GPT2Config, GPT2LMHeadModel
    cfg = GPT2Config(vocab_size=32, n_positions=16, n_layer=2, n_head=2, n_embd=16,
                     resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    cfg._attn_implementation = "eager"
    reference = GPT2LMHeadModel(cfg).eval()
    model = tiny_model().eval()
    copy_hf_weights(model, reference)
    x = torch.tensor([[1, 5, 2, 8, 7], [8, 4, 3, 0, 1]])
    with torch.no_grad():
        torch.testing.assert_close(model(x), reference(x).logits, atol=2e-6, rtol=2e-5)


def test_gradient_checkpointing_matches_gradients():
    plain, checkpointed = tiny_model(), tiny_model()
    checkpointed.load_state_dict(plain.state_dict())
    checkpointed.gradient_checkpointing = True
    x = torch.tensor([[1, 2, 3, 4]])
    plain(x).square().sum().backward()
    checkpointed(x).square().sum().backward()
    for first, second in zip(plain.parameters(), checkpointed.parameters()):
        torch.testing.assert_close(first.grad, second.grad, rtol=0, atol=0)


def test_switching_format_keeps_master_parameters():
    model = tiny_model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model.set_weight_format(QuantSpec("block_fp8_e4m3"))
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)


MIXED_RULES = {"transformer.wte.weight": "block_int8", "transformer.h.0.*": "fp16",
               "transformer.h.*.mlp.c_fc.weight": "block_fp8_e5m2"}


def test_layer_formats_assign_each_tensor_and_first_rule_wins():
    model = tiny_model("block_fp8_e4m3")
    model.set_weight_format(model.spec, MIXED_RULES)
    block0, block1 = model.transformer.h
    assert block0.mlp.c_fc.spec.name == "fp16"  # transformer.h.0.* is listed first
    assert block1.mlp.c_fc.spec.name == "block_fp8_e5m2"
    assert block0.attn.c_attn.spec.name == "fp16"
    assert block1.attn.c_attn.spec.name == "block_fp8_e4m3"
    assert model.spec_for("transformer.wte.weight").name == "block_int8"
    assert model.spec_for("lm_head.weight").name == "block_int8"
    assert model.spec_for("transformer.wpe.weight").name == "block_fp8_e4m3"


@pytest.mark.parametrize("fmt", FORMATS)
def test_uniform_results_do_not_depend_on_layer_formats(fmt):
    uniform = tiny_model(fmt).eval()
    empty = tiny_model(fmt).eval()
    everything = tiny_model().eval()
    empty.load_state_dict(uniform.state_dict())
    everything.load_state_dict(uniform.state_dict())
    empty.set_weight_format(QuantSpec(fmt), {})
    everything.set_weight_format(QuantSpec("fp32"), {"*": fmt})
    x = torch.tensor([[1, 3, 4, 8]])
    with torch.no_grad():
        expected = uniform(x)
        torch.testing.assert_close(empty(x), expected, atol=0, rtol=0)
        torch.testing.assert_close(everything(x), expected, atol=0, rtol=0)


def test_single_layer_rule_changes_logits():
    plain, mixed = tiny_model().eval(), tiny_model().eval()
    mixed.load_state_dict(plain.state_dict())
    mixed.set_weight_format(QuantSpec("fp32"), {"transformer.h.1.mlp.c_proj.weight": "block_fp8_e5m2"})
    x = torch.tensor([[1, 3, 4, 8]])
    with torch.no_grad():
        assert not torch.equal(plain(x), mixed(x))
    assert mixed.transformer.h[0].mlp.c_proj.spec.name == "fp32"


@pytest.mark.parametrize("pattern", ["transformer.h.99.*", "lm_head.weight", "transformer.ln_f.weight"])
def test_layer_format_rule_must_match_a_quantized_weight(pattern):
    model = tiny_model()
    with pytest.raises(ValueError, match="match no quantized weight"):
        model.set_weight_format(model.spec, {pattern: "fp16"})


def test_disabled_embedding_quantization_overrides_layer_formats():
    model = tiny_model("block_fp8_e4m3", embeddings=False)
    model.set_weight_format(model.spec, {"transformer.wte.weight": "fp16"})
    assert model.spec_for("transformer.wte.weight").name == "fp32"
    assert "transformer.wte.weight" not in model.quantized_parameter_names()


def test_mixed_export_matches_inference_and_stores_tied_head_once(tmp_path):
    model = tiny_model("block_fp8_e4m3").eval()
    model.set_weight_format(model.spec, MIXED_RULES)
    config = TrainConfig(model="tiny", init="random", weight_format="block_fp8_e4m3",
                         layer_formats=MIXED_RULES, context_length=8, eval_stride=4).validate()
    x = torch.tensor([[1, 3, 4, 8]])
    with torch.no_grad():
        expected = model(x)
    export_packed(model, config, tmp_path / "packed.pt")
    restored, saved, artifact = load_packed(tmp_path / "packed.pt")
    weights = artifact["weights"]
    assert weights["transformer.wte.weight"]["format"] == "block_int8"
    assert weights["transformer.h.0.attn.c_attn.weight"]["format"] == "fp16"
    assert weights["transformer.h.1.mlp.c_fc.weight"]["format"] == "block_fp8_e5m2"
    assert weights["transformer.h.1.attn.c_attn.weight"]["format"] == "block_fp8_e4m3"
    assert "lm_head.weight" not in weights
    assert restored.transformer.wte.weight is restored.lm_head.weight
    assert restored.spec.name == "fp32" and restored.layer_formats == {}
    assert saved.layer_formats == MIXED_RULES
    with torch.no_grad():
        torch.testing.assert_close(restored(x), expected, atol=0, rtol=0)


def test_export_rejects_layer_formats_that_disagree_with_config(tmp_path):
    model = tiny_model("block_fp8_e4m3")
    model.set_weight_format(model.spec, MIXED_RULES)
    config = TrainConfig(model="tiny", init="random", weight_format="block_fp8_e4m3",
                         context_length=8, eval_stride=4).validate()
    with pytest.raises(ValueError, match="disagree"):
        export_packed(model, config, tmp_path / "packed.pt")
