"""Inference with weights kept packed in device memory.

Each layer decodes its own weight right before use and frees it afterwards, so
resident weight memory is the packed size. RTX 40-series and H100 GPUs have no
FP6 or FP4 matrix units; arithmetic runs in the chosen FP32/FP16/BF16 dtype.
"""
import time

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .engine import autocast_context, configure_runtime, resolve_device, synchronize
from .export import load_packed
from .formats import QuantSpec
from .quantization import pack_weight, unpack_weight

COMPUTE_FORMATS = {"fp32": "fp32", "amp_fp16": "fp16", "amp_bf16": "bf16"}


class PackedWeight(nn.Module):
    """A pack_weight record whose payload and scales move with the model."""

    def __init__(self, record):
        super().__init__()
        self.meta = {k: v for k, v in record.items() if k not in ("payload", "scale")}
        self.register_buffer("payload", record["payload"])
        self.register_buffer("scale", record.get("scale"))
        # Rows can be decoded alone if each one is a whole number of bytes and blocks.
        rows, width = self.meta["shape"]
        self.separable = (self.payload.numel() % rows == 0 and width % 4 == 0 and
                          (not self.meta["format"].startswith("block_") or width % self.meta["block_size"] == 0))

    def decode(self) -> Tensor:
        """Whole weight in the active autocast dtype, as F.linear would cast it."""
        device = self.payload.device.type
        dtype = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else torch.float32
        return unpack_weight({**self.meta, "payload": self.payload, "scale": self.scale}, dtype)

    def rows(self, index: Tensor) -> Tensor:
        """FP32 embedding lookup that decodes only the requested rows."""
        record = {**self.meta, "payload": self.payload, "scale": self.scale}
        if not self.separable:
            return F.embedding(index, unpack_weight(record))
        rows, width = self.meta["shape"]
        flat = index.reshape(-1)
        record.update(payload=self.payload.reshape(rows, -1)[flat].reshape(-1),
                      shape=[*index.shape, width], numel=flat.numel() * width)
        if self.meta["format"].startswith("block_"):
            record["scale"] = self.scale.reshape(rows, -1)[flat].reshape(-1, 1)
        return unpack_weight(record)


def load_runtime(path, device, *, dense_format=None):
    """Load a packed export without expanding it on the device.

    dense_format="bf16" (or fp16, fp32) instead stores decoded weights, which
    uses more memory but skips decoding: the conventional deployment.
    """
    model, config, artifact = load_packed(path)
    for name, record in artifact["weights"].items():
        module = model.get_submodule(name.removesuffix(".weight"))
        if dense_format:
            record = pack_weight(unpack_weight(record), QuantSpec(dense_format))
        module.packed = PackedWeight(record)
        module.register_parameter("weight", None)
        if name == "transformer.wte.weight":
            model.lm_head.register_parameter("weight", None)
    return model.to(device).eval(), config


def model_bytes(model):
    return sum(t.numel() * t.element_size() for t in (*model.parameters(), *model.buffers()))


@torch.inference_mode()
def benchmark(path, config, *, repeats=20, warmup=5):
    """Forward-pass speed and memory, packed versus decoded weights, same arithmetic."""
    device = resolve_device(config.device)
    configure_runtime(config, device)
    rows = []
    for mode, dense in (("dense_fp32", "fp32"), ("dense_compute_dtype", COMPUTE_FORMATS[config.compute]),
                        ("packed", None)):
        if mode == "dense_compute_dtype" and dense == "fp32":
            continue
        model, _ = load_runtime(path, device, dense_format=dense)
        x = torch.randint(model.config.vocab_size, (config.eval_batch_size, config.context_length), device=device,
                          generator=torch.Generator(device).manual_seed(config.seed))
        times = []
        for step in range(warmup + repeats):
            if step == warmup and device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            synchronize(device)
            started = time.perf_counter()
            with autocast_context(config, device):
                logits = model(x)
            synchronize(device)
            times.append(time.perf_counter() - started)
            del logits
        median = sorted(times[warmup:])[repeats // 2]
        rows.append({"mode": mode, "weight_bytes": model_bytes(model),
                     "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                     "median_ms": 1000 * median, "tokens_per_second": x.numel() / median})
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "compute": config.compute, "batch_size": config.eval_batch_size,
            "context_length": config.context_length, "repeats": repeats, "results": rows}
