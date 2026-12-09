"""Weight-only quantization with FP32 master parameters and identity STE.

FP8 casts supply the actual E4M3FN / E5M2 rounding rules. PyTorch has no FP6 or
packed FP4 casts, so those are encoded here and bit-packed: four FP6 values in
three bytes, two FP4 values in one. Linear layers run on dequantized weights;
there are no native FP8, FP6, or FP4 matrix kernels here.
"""
from functools import lru_cache
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .formats import FORMATS, MINIFLOATS, QuantSpec, canonical_format

CAST_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
FP8_DTYPES = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}
FP8_MAX = {"e4m3": 448.0, "e5m2": 57344.0}
MINIFLOAT_MAX = {"e2m3": 7.5, "e3m2": 28.0, "e2m1": 6.0}


def encode_minifloat(values: Tensor, exponent_bits: int, mantissa_bits: int) -> Tensor:
    """Round in-range FP32 values half-to-even; return one sign/exponent/mantissa code per byte."""
    min_exponent = 2 - 2 ** (exponent_bits - 1)
    magnitude = values.abs()
    # Clamping first also gives zero the subnormal exponent; frexp(0) alone would not.
    exponent = torch.frexp(magnitude.clamp_min(2.0 ** min_exponent)).exponent - 1
    steps = torch.ldexp(magnitude, mantissa_bits - exponent).round().int()
    # Positive codes are consecutive, so subnormals and rounding carries need no special case.
    code = ((exponent - min_exponent) << mantissa_bits) + steps
    code = code.clamp(0, 2 ** (exponent_bits + mantissa_bits) - 1)
    return (code + (torch.signbit(values).int() << (exponent_bits + mantissa_bits))).to(torch.uint8)


def pack_bits(codes: Tensor, bits: int) -> Tensor:
    """Pack a flat stream of 6-bit or 4-bit codes, first code in the lowest bits."""
    if bits == 4:
        a, b = F.pad(codes, (0, -codes.numel() % 2)).reshape(-1, 2).unbind(1)
        return a | (b << 4)
    a, b, c, d = F.pad(codes, (0, -codes.numel() % 4)).reshape(-1, 4).unbind(1)
    return torch.stack((a | (b << 6), (b >> 2) | (c << 4), (c >> 4) | (d << 2)), 1).reshape(-1)


def unpack_bits(payload: Tensor, bits: int) -> Tensor:
    """Invert pack_bits. The result can include codes added as padding."""
    if bits == 4:
        return torch.stack((payload & 15, payload >> 4), 1).reshape(-1)
    a, b, c = payload.reshape(-1, 3).unbind(1)
    return torch.stack((a & 63, (a >> 6) | ((b & 15) << 2), (b >> 4) | ((c & 3) << 4), c >> 2), 1).reshape(-1)


@lru_cache(maxsize=None)
def minifloat_table(family: str, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Value of every code; exactly representable in FP16, BF16, and FP32."""
    exponent_bits, mantissa_bits = MINIFLOATS[family]
    bias, steps = 2 ** (exponent_bits - 1) - 1, 2 ** mantissa_bits
    positive = [(m / steps if e == 0 else 1 + m / steps) * 2.0 ** (max(e, 1) - bias)
                for e in range(2 ** exponent_bits) for m in range(steps)]
    with torch.inference_mode(False):  # A cached table must also work in training.
        return torch.tensor(positive + [-v for v in positive], device=device, dtype=dtype)


@torch.no_grad()
def pack_weight(weight: Tensor, spec: QuantSpec) -> dict[str, Any]:
    """Encode one tensor, including real byte payloads and stored scales.

    Blocks follow contiguous PyTorch order, independently per tensor, and
    may cross output-channel boundaries. The final block is zero padded.
    Scale rounding happens BEFORE payload quantization, including training.
    """
    w = weight.detach().float().contiguous()
    if w.numel() == 0:
        raise ValueError("Cannot quantize an empty tensor")
    meta: dict[str, Any] = {"format": spec.name, "shape": list(w.shape),
                            "numel": w.numel(), "block_size": spec.block_size}
    if spec.name in CAST_DTYPES:
        # FP16 overflows deliberately remain visible (not silently saturated).
        meta["payload"] = w.to(CAST_DTYPES[spec.name])
        return meta

    blocked = spec.name.startswith("block_")
    family = "int8" if spec.name == "block_int8" else spec.name.rsplit("_", 1)[1]
    limit = 127.0 if family == "int8" else {**FP8_MAX, **MINIFLOAT_MAX}[family]
    if blocked:
        flat = w.reshape(-1)
        padding = (-flat.numel()) % spec.block_size
        values = F.pad(flat, (0, padding)).reshape(-1, spec.block_size)
    else:
        values = w.reshape(1, -1)
    amax = values.abs().amax(dim=1, keepdim=True)
    scale = amax / limit
    if blocked:
        # Include the smallest FP16 subnormal, not just finfo.tiny (normal).
        scale = scale.clamp(min=2.0 ** -24, max=65504.0).to(torch.float16)
    else:
        scale = scale.clamp_min(torch.finfo(torch.float32).tiny)
    # An all-zero block has a canonical, nonzero scale and all-zero payload.
    scale = torch.where(amax == 0, torch.ones_like(scale), scale)
    normalized = (values / scale.float()).clamp(-limit, limit)
    if family == "int8":
        payload = normalized.round().to(torch.int8).reshape(-1)
    elif family in MINIFLOATS:
        payload = pack_bits(encode_minifloat(normalized, *MINIFLOATS[family]).reshape(-1),
                            1 + sum(MINIFLOATS[family]))
    else:
        try:
            payload = normalized.to(FP8_DTYPES[family]).view(torch.uint8).reshape(-1)
        except (RuntimeError, TypeError) as exc:
            raise RuntimeError("FP8 casts are unavailable on this backend. Use a "
                               "matching PyTorch >=2.6 CPU/CUDA installation.") from exc
    meta.update(payload=payload, scale=scale)
    return meta


@torch.no_grad()
def unpack_weight(packed: dict[str, Any], dtype: torch.dtype = torch.float32) -> Tensor:
    """Decode a pack_weight record on the payload's device.

    Any dtype gives the FP32 reconstruction rounded once, without allocating it.
    """
    name = canonical_format(packed["format"])
    payload = packed["payload"]
    if name in CAST_DTYPES:
        return payload.to(dtype).reshape(packed["shape"])
    family = name.rsplit("_", 1)[1]
    if family == "int8":
        values = payload.to(dtype)
    elif family in MINIFLOATS:
        codes = unpack_bits(payload, 1 + sum(MINIFLOATS[family]))
        values = minifloat_table(family, payload.device, dtype).index_select(0, codes.int())
    else:
        values = payload.contiguous().view(FP8_DTYPES[family]).to(dtype)
    if name.startswith("block_"):
        # Bit packing can append up to three codes after the last block.
        values = values[:packed["scale"].numel() * packed["block_size"]].reshape(-1, packed["block_size"])
    else:
        values = values[:packed["numel"]].reshape(1, -1)
    # Multiply in FP32, then round into the output.
    result = torch.mul(values, packed["scale"].float(), out=torch.empty_like(values))
    return result.reshape(-1)[:packed["numel"]].reshape(packed["shape"])


def packed_bytes(record: dict[str, Any]) -> int:
    """Stored payload and scale bytes of a pack_weight record."""
    return sum(record[key].numel() * record[key].element_size() for key in ("payload", "scale") if key in record)


class _WeightSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight: Tensor, spec: QuantSpec) -> Tensor:
        return unpack_weight(pack_weight(weight, spec))

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        # Identity straight-through estimator; scales are not learned.
        return grad_output, None


def quantize_weight(weight: Tensor, spec: QuantSpec) -> Tensor:
    if spec.name == "fp32":
        return weight
    return _WeightSTE.apply(weight, spec)


class QuantLinear(nn.Linear):
    def __init__(self, *args, spec: QuantSpec, **kwargs):
        super().__init__(*args, **kwargs)
        self.spec = spec
        self.packed = None  # runtime.PackedWeight, replacing the weight for inference

    def forward(self, x: Tensor) -> Tensor:
        weight = quantize_weight(self.weight, self.spec) if self.packed is None else self.packed.decode()
        return F.linear(x, weight, self.bias)


