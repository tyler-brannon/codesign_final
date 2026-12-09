import pytest
import torch

from gpt2_precision.quantization import (
    FORMATS, QuantSpec, canonical_format, encode_minifloat, minifloat_table, pack_bits, pack_weight,
    packed_bytes, quantize_weight, unpack_bits, unpack_weight,
)
from gpt2_precision.formats import MINIFLOATS

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))]
SUB_BYTE = [fmt for fmt in FORMATS if fmt.rsplit("_", 1)[-1] in MINIFLOATS]


@pytest.mark.parametrize("fmt", FORMATS)
def test_quantization_preserves_shape_and_finite_values(fmt):
    w = torch.linspace(-0.7, 0.9, 105).reshape(3, 5, 7)
    restored = unpack_weight(pack_weight(w, QuantSpec(fmt)))
    assert restored.shape == w.shape
    assert torch.isfinite(restored).all()
    # E5M2 worst relative bin spacing; FP4's top values are 4 and 6, so half a gap is 1/6 of the maximum.
    assert (restored - w).abs().max() <= (0.151 if "fp4" in fmt else 0.13)


@pytest.mark.parametrize("fmt", FORMATS)
def test_identity_straight_through_gradient(fmt):
    w = torch.linspace(-0.23, 0.91, 65, requires_grad=True)
    coefficients = torch.linspace(1, 3, 65)
    (quantize_weight(w, QuantSpec(fmt)) * coefficients).sum().backward()
    torch.testing.assert_close(w.grad, coefficients, rtol=0, atol=0)


@pytest.mark.parametrize("fmt", ["block_fp8_e4m3", "block_fp8_e5m2", "block_int8"])
def test_tail_padding_zero_block_and_fp16_scale(fmt):
    w = torch.cat([torch.zeros(32), torch.ones(32) * 0.1, torch.tensor([-0.3])])
    packed = pack_weight(w, QuantSpec(fmt))
    assert packed["payload"].numel() == 96
    assert packed["payload"].element_size() == 1
    assert packed["scale"].shape == (3, 1)
    assert packed["scale"].dtype == torch.float16
    assert packed["scale"].numel() * packed["scale"].element_size() == 6
    assert packed["scale"][0, 0] == 1
    restored = unpack_weight(packed)
    assert restored.shape == (65,)
    assert torch.equal(restored[:32], torch.zeros(32))
    assert restored[-1] < 0


@pytest.mark.parametrize("fmt", ["block_fp8_e4m3", "block_fp8_e5m2", "block_int8"])
def test_one_block_does_not_change_other_blocks(fmt):
    w = torch.linspace(0.0001, 0.01, 64)
    initial = unpack_weight(pack_weight(w, QuantSpec(fmt)))
    w[32:] *= 1000
    modified = unpack_weight(pack_weight(w, QuantSpec(fmt)))
    torch.testing.assert_close(initial[:32], modified[:32], atol=0, rtol=0)


@pytest.mark.parametrize("fmt", ["fp8_e4m3", "fp8_e5m2", "block_fp8_e4m3", "block_fp8_e5m2"])
def test_payload_uses_stored_scale_and_native_fp8_cast(fmt):
    w = torch.linspace(-0.1203, 0.2307, 64)
    packed = pack_weight(w, QuantSpec(fmt))
    dtype = torch.float8_e4m3fn if fmt.endswith("e4m3") else torch.float8_e5m2
    limit = torch.finfo(dtype).max
    values = w.reshape(-1, 32) if fmt.startswith("block_") else w.reshape(1, -1)
    normalized = (values / packed["scale"].float()).clamp(-limit, limit)
    expected_bytes = normalized.to(dtype).view(torch.uint8).reshape(-1)
    assert torch.equal(packed["payload"], expected_bytes)
    expected = (normalized.to(dtype).float() * packed["scale"].float()).flatten()
    torch.testing.assert_close(unpack_weight(packed), expected, rtol=0, atol=0)


@pytest.mark.parametrize("fmt,limit", [("block_fp8_e4m3", 448), ("block_fp8_e5m2", 57344)])
def test_scale_is_amax_divided_by_max_value_then_rounded_to_fp16(fmt, limit):
    w = torch.cat([torch.linspace(-0.1, 0.2307, 32), torch.linspace(-1.001, 0.5, 32)])
    p = pack_weight(w, QuantSpec(fmt))
    expected = torch.tensor([[0.2307 / limit], [1.001 / limit]]).half()
    torch.testing.assert_close(p["scale"], expected, rtol=0, atol=0)


def test_fp16_matches_cast_and_uses_two_bytes():
    w = torch.tensor([0.123456, -1.23456, 0.0])
    p = pack_weight(w, QuantSpec("fp16"))
    assert p["payload"].dtype == torch.float16
    torch.testing.assert_close(unpack_weight(p), w.half().float(), rtol=0, atol=0)


def test_fp32_is_identity_and_typo_alias_is_explicit():
    w = torch.randn(20, requires_grad=True)
    assert quantize_weight(w, QuantSpec("fp32")) is w
    assert canonical_format("M5M2") == "fp8_e5m2"
    with pytest.raises(ValueError):
        QuantSpec("fp7")
    with pytest.raises(ValueError):
        QuantSpec("fp32", block_size=0)


@pytest.mark.parametrize("fmt", ["block_fp8_e4m3", "block_fp8_e5m2", "block_int8"])
def test_small_and_large_weights_saturate_finitely(fmt):
    for value in (1e-15, 1e15):
        p = pack_weight(torch.full((33,), value), QuantSpec(fmt))
        assert (p["scale"] > 0).all()
        assert torch.isfinite(unpack_weight(p)).all()


# Every non-negative value of each element type, from the OCP Microscaling specification.
OCP_VALUES = {
    "e2m1": [0, 0.5, 1, 1.5, 2, 3, 4, 6],
    "e2m3": [i / 8 for i in range(16)] + [i / 4 for i in range(8, 16)] + [i / 2 for i in range(8, 16)],
    "e3m2": [0, .0625, .125, .1875, .25, .3125, .375, .4375, .5, .625, .75, .875, 1, 1.25, 1.5, 1.75,
             2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28]}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("family", MINIFLOATS)
def test_minifloat_values_and_nearest_even_rounding(family, device):
    values = torch.tensor(OCP_VALUES[family], device=device, dtype=torch.float32)
    table = minifloat_table(family, torch.device(device), torch.float32)
    assert torch.equal(table, torch.cat([values, -values]))
    codes = torch.arange(len(values), device=device)
    assert torch.equal(encode_minifloat(values, *MINIFLOATS[family]).long(), codes)
    assert torch.equal(encode_minifloat(-values, *MINIFLOATS[family]).long(), codes + len(values))
    middle = (values[1:] + values[:-1]) / 2
    even = codes[:-1] + codes[:-1] % 2
    assert torch.equal(encode_minifloat(middle, *MINIFLOATS[family]).long(), even)
    for offset, expected in ((1 - 1e-5, codes[:-1]), (1 + 1e-5, codes[1:])):
        assert torch.equal(encode_minifloat(middle * offset, *MINIFLOATS[family]).long(), expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,bits,limit", [(torch.float8_e4m3fn, (4, 3), 448), (torch.float8_e5m2, (5, 2), 57344)])
def test_minifloat_encoder_agrees_with_native_fp8_casts(dtype, bits, limit, device):
    generator = torch.Generator().manual_seed(0)
    w = torch.randn(200_000, generator=generator) * torch.exp2(torch.rand(200_000, generator=generator) * 34 - 20)
    w = torch.cat([w.clamp(-limit, limit), torch.tensor([0.0, -0.0])]).to(device)
    assert torch.equal(encode_minifloat(w, *bits), w.to(dtype).view(torch.uint8))


@pytest.mark.parametrize("bits", [4, 6])
def test_bit_packing_round_trip_for_every_tail_length(bits):
    for count in range(1, 70):
        codes = (torch.arange(count) * 37 % 2 ** bits).to(torch.uint8)
        payload = pack_bits(codes, bits)
        group = 2 if bits == 4 else 4
        assert payload.numel() == -(-count // group) * group * bits // 8
        assert torch.equal(unpack_bits(payload, bits)[:count], codes)


@pytest.mark.parametrize("fmt,bits", [("bf16", 16), ("fp6_e2m3", 6), ("fp6_e3m2", 6), ("fp4_e2m1", 4),
                                      ("block_fp6_e2m3", 6.5), ("block_fp6_e3m2", 6.5), ("block_fp4_e2m1", 4.5)])
def test_stored_bits_per_weight(fmt, bits):
    record = pack_weight(torch.randn(64, 32), QuantSpec(fmt))
    tensor_scale = 4 if fmt.startswith(("fp6", "fp4")) else 0
    assert packed_bytes(record) == 2048 * bits / 8 + tensor_scale


@pytest.mark.parametrize("fmt", SUB_BYTE)
@pytest.mark.parametrize("block_size", [1, 3, 5, 32])
def test_sub_byte_formats_pick_the_nearest_value_for_any_block_size(fmt, block_size):
    w = torch.randn(7, 13, generator=torch.Generator().manual_seed(1))
    record = pack_weight(w, QuantSpec(fmt, block_size))
    scale = record["scale"].float()
    if fmt.startswith("block_"):
        scale = scale.expand(-1, block_size).reshape(-1)[:w.numel()].reshape(w.shape)
    values = minifloat_table(fmt.rsplit("_", 1)[1], torch.device("cpu"), torch.float32)
    nearest = (w / scale)[..., None].sub(values).abs().amin(-1) * scale
    torch.testing.assert_close((unpack_weight(record) - w).abs(), nearest, atol=1e-6, rtol=0)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_decoding_to_compute_dtype_equals_rounded_fp32_decode(fmt, device, dtype):
    w = torch.randn(37, 41, generator=torch.Generator().manual_seed(2)).to(device)
    record = pack_weight(w, QuantSpec(fmt))
    assert torch.equal(unpack_weight(record, dtype), unpack_weight(record).to(dtype))


@pytest.mark.parametrize("fmt", SUB_BYTE)
def test_nan_weights_stay_visible_in_sub_byte_formats(fmt):
    assert unpack_weight(pack_weight(torch.tensor([1.0, float("nan")]), QuantSpec(fmt))).isnan().any()


@pytest.mark.parametrize("fmt", [fmt for fmt in FORMATS if fmt != "fp32"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_and_cpu_encode_equally(fmt):
    w = torch.randn(129, 67, generator=torch.Generator().manual_seed(3))
    cpu, gpu = pack_weight(w, QuantSpec(fmt)), pack_weight(w.cuda(), QuantSpec(fmt))
    assert torch.equal(cpu["payload"], gpu["payload"].cpu())
    if "scale" in cpu:  # CUDA division by a constant can differ in the last FP32 bit.
        torch.testing.assert_close(cpu["scale"], gpu["scale"].cpu(), atol=0, rtol=2e-7)
