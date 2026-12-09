"""Packed inference artifacts; shared parameters are stored exactly once."""
from pathlib import Path

import torch

from .config import TrainConfig
from .formats import QuantSpec
from .model import build_model
from .quantization import pack_weight, unpack_weight


@torch.no_grad()
def export_packed(model, config, path, *, source_epoch=None):
    names = model.quantized_parameter_names()
    state = model.state_dict()
    seen, aliases = {}, {}
    for name, param in model.named_parameters(remove_duplicate=False):
        if id(param) in seen:
            aliases[name] = seen[id(param)]
        else:
            seen[id(param)] = name
    records, other = {}, {}
    payload_bytes = scale_bytes = other_bytes = fp32_bytes = 0
    spec = QuantSpec(config.weight_format, config.block_size)
    if (model.spec != spec or model.quantize_embeddings != config.quantize_embeddings
            or model.layer_formats != config.layer_formats):
        raise ValueError("Model precision and export configuration disagree")
    for name, tensor in state.items():
        if name in aliases:
            continue
        tensor = tensor.detach().cpu().contiguous()
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite parameter: {name}")
        fp32_bytes += tensor.numel() * tensor.element_size()
        if name in names:
            record = pack_weight(tensor, model.spec_for(name))
            if not torch.isfinite(unpack_weight(record)).all():
                raise ValueError(f"Quantization overflow: {name}")
            records[name] = record
            payload_bytes += record["payload"].numel() * record["payload"].element_size()
            if "scale" in record:
                scale_bytes += record["scale"].numel() * record["scale"].element_size()
        else:
            other[name] = tensor
            other_bytes += tensor.numel() * tensor.element_size()
    storage = {"weight_payload_bytes": payload_bytes, "scale_bytes": scale_bytes,
        "other_tensor_bytes": other_bytes, "total_tensor_bytes": payload_bytes + scale_bytes + other_bytes,
        "fp32_unique_parameter_bytes": fp32_bytes,
        "compression_ratio": fp32_bytes / (payload_bytes + scale_bytes + other_bytes)}
    artifact = {"kind": "gpt2_precision_packed", "version": 1,
        "config": config.to_dict(), "model_config": model.config.to_dict(),
        "source_epoch": source_epoch, "weights": records, "other_state": other,
        "aliases": aliases, "storage": storage}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(artifact, temporary)
    temporary.replace(path)
    return storage


def load_packed(path):
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if artifact.get("kind") != "gpt2_precision_packed" or artifact.get("version") != 1:
        raise ValueError("Not a supported gpt2-precision packed artifact")
    config = TrainConfig(**artifact["config"]).validate()
    model = build_model(config, model_config=artifact["model_config"], initialize=False)
    state = dict(artifact["other_state"])
    state.update({name: unpack_weight(record) for name, record in artifact["weights"].items()})
    for name, original in artifact["aliases"].items():
        state[name] = state[original]
    model.load_state_dict(state, strict=True)
    # Decoded weights MUST NOT be dynamically scaled and quantized a second time.
    model.set_weight_format(QuantSpec("fp32"))
    model.eval()
    return model, config, artifact
