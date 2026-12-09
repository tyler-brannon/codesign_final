import pytest
import torch

from gpt2_precision.config import TrainConfig
from gpt2_precision.engine import autocast_context
from gpt2_precision.export import export_packed
from gpt2_precision.formats import FORMATS, QuantSpec
from gpt2_precision.model import GPT2, ModelConfig
from gpt2_precision.runtime import load_runtime, model_bytes

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("device,compute", [("cpu", "fp32"), ("cpu", "amp_bf16")] + [
    pytest.param("cuda", compute, marks=CUDA) for compute in ("fp32", "amp_fp16", "amp_bf16")])
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("width", [16, 64])  # 16: 32-weight blocks cross rows
def test_packed_runtime_matches_simulated_quantization_exactly(tmp_path, fmt, width, device, compute):
    torch.manual_seed(0)
    model = GPT2(ModelConfig(vocab_size=33, n_positions=16, n_layer=2, n_head=2, n_embd=width, dropout=0),
                 QuantSpec(fmt)).eval()
    config = TrainConfig(model="tiny", init="random", weight_format=fmt, context_length=8, eval_stride=4,
                         compute=compute).validate()
    storage = export_packed(model, config, tmp_path / "packed.pt")
    # Compare on one device: CPU and CUDA can differ in the last bit of a tensor-wide scale.
    runtime, _ = load_runtime(tmp_path / "packed.pt", device)
    assert model_bytes(runtime) == storage["total_tensor_bytes"]
    assert not any(name.endswith("c_fc.weight") or "wte" in name or "lm_head" in name
                   for name, _ in runtime.named_parameters())
    dense, _ = load_runtime(tmp_path / "packed.pt", device, dense_format="fp32")
    x = torch.tensor([[1, 5, 2, 32], [8, 4, 3, 0]], device=device)
    with torch.inference_mode(), autocast_context(config, torch.device(device)):
        expected = dense(x)
        assert torch.equal(runtime(x), expected)
        if device == "cpu":
            assert torch.equal(model(x), expected)
