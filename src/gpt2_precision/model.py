"""Native PyTorch GPT-2: pre-LN, causal attention, GELU MLP, tied head.

Hugging Face is used only for importing pretrained weights and tokenization.
Linear weights use [output, input] layout, so GPT-2 Conv1D weights transpose.
"""
from dataclasses import asdict, dataclass
from fnmatch import fnmatchcase
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import MODEL_SIZES
from .formats import QuantSpec, resolve_format
from .quantization import QuantLinear, quantize_weight

EMBEDDING_WEIGHTS = ("transformer.wte.weight", "transformer.wpe.weight")


@dataclass
class ModelConfig:
    vocab_size: int = 50257
    n_positions: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.1
    layer_norm_epsilon: float = 1e-5

    def to_dict(self):
        return asdict(self)


class Attention(nn.Module):
    def __init__(self, cfg, spec):
        super().__init__()
        self.n_head = cfg.n_head
        self.c_attn = QuantLinear(cfg.n_embd, 3 * cfg.n_embd, spec=spec)
        self.c_proj = QuantLinear(cfg.n_embd, cfg.n_embd, spec=spec)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.attn_pdrop = cfg.dropout

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.c_attn(x).split(width, dim=-1)
        q, k, v = (t.reshape(batch, length, self.n_head, width // self.n_head).transpose(1, 2)
                   for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                     dropout_p=self.attn_pdrop if self.training else 0.0)
        out = out.transpose(1, 2).contiguous().reshape(batch, length, width)
        return self.resid_dropout(self.c_proj(out))


class MLP(nn.Module):
    def __init__(self, cfg, spec):
        super().__init__()
        self.c_fc = QuantLinear(cfg.n_embd, 4 * cfg.n_embd, spec=spec)
        self.c_proj = QuantLinear(4 * cfg.n_embd, cfg.n_embd, spec=spec)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x), approximate="tanh")))


class Block(nn.Module):
    def __init__(self, cfg, spec):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, eps=cfg.layer_norm_epsilon)
        self.attn = Attention(cfg, spec)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, eps=cfg.layer_norm_epsilon)
        self.mlp = MLP(cfg, spec)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class GPT2(nn.Module):
    def __init__(self, cfg: ModelConfig, spec=QuantSpec(), *, quantize_embeddings=True,
                 gradient_checkpointing=False):
        super().__init__()
        if cfg.n_embd % cfg.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        self.config = cfg
        self.spec = spec
        self.layer_formats = {}
        self.quantize_embeddings = quantize_embeddings
        self.gradient_checkpointing = gradient_checkpointing
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(cfg.vocab_size, cfg.n_embd),
            "wpe": nn.Embedding(cfg.n_positions, cfg.n_embd),
            "drop": nn.Dropout(cfg.dropout),
            "h": nn.ModuleList([Block(cfg, spec) for _ in range(cfg.n_layer)]),
            "ln_f": nn.LayerNorm(cfg.n_embd, eps=cfg.layer_norm_epsilon),
        })
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        for name, param in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))
        self.lm_head.weight = self.transformer.wte.weight

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def spec_for(self, name):
        """Format of one parameter. The tied output head always follows wte."""
        if name == "lm_head.weight":
            name = "transformer.wte.weight"
        if name in EMBEDDING_WEIGHTS and not self.quantize_embeddings:
            return QuantSpec("fp32")
        return QuantSpec(resolve_format(name, self.spec.name, self.layer_formats), self.spec.block_size)

    def set_weight_format(self, spec, layer_formats=None):
        linears = {f"{name}.weight": module for name, module in self.named_modules()
                   if isinstance(module, QuantLinear)}
        rules = dict(layer_formats or {})
        targets = [*linears, *EMBEDDING_WEIGHTS]
        if unused := [p for p in rules if not any(fnmatchcase(name, p) for name in targets)]:
            raise ValueError(f"layer_formats patterns match no quantized weight: {unused}")
        self.spec = spec
        self.layer_formats = rules
        for name, module in linears.items():
            module.spec = self.spec_for(name)

    def quantized_parameter_names(self):
        names = {f"{name}.weight" for name, module in self.named_modules()
                 if isinstance(module, QuantLinear)}
        if self.quantize_embeddings:
            names.update((*EMBEDDING_WEIGHTS, "lm_head.weight"))
        return names

    def _embed(self, name, index):
        """Looked-up rows, plus the quantized matrix unless it stays packed."""
        module = self.transformer[name]
        if getattr(module, "packed", None) is not None:
            return module.packed.rows(index), None
        weight = quantize_weight(module.weight, self.spec_for(f"transformer.{name}.weight"))
        return F.embedding(index, weight), weight

    def forward(self, input_ids):
        if input_ids.ndim != 2 or not 1 <= input_ids.shape[1] <= self.config.n_positions:
            raise ValueError("input_ids must have shape [batch, time] within the context limit")
        # One quantization and one shared gradient path for embedding AND head.
        (tokens, token_weight), (positions, _) = (
            self._embed(name, index) for name, index in
            (("wte", input_ids), ("wpe", torch.arange(input_ids.shape[1], device=input_ids.device))))
        x = tokens + positions
        x = self.transformer.drop(x)
        for block in self.transformer.h:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.transformer.ln_f(x)
        if token_weight is None:
            token_weight = self.transformer.wte.packed.decode()
        return F.linear(x, token_weight)


def copy_hf_weights(model, hf_model):
    """Import a standard GPT2LMHeadModel; also exercised by the parity test."""
    hcfg = hf_model.config
    for name in ("vocab_size", "n_positions", "n_layer", "n_head", "n_embd"):
        if getattr(hcfg, name) != getattr(model.config, name):
            raise ValueError(f"Pretrained model has incompatible {name}")
    if hcfg.activation_function != "gelu_new" or hcfg.n_inner not in (None, 4 * hcfg.n_embd):
        raise ValueError("Only the standard GPT-2 GELU MLP is supported")
    transpose = (".attn.c_attn.weight", ".attn.c_proj.weight",
                 ".mlp.c_fc.weight", ".mlp.c_proj.weight")
    source = hf_model.state_dict()
    target = model.state_dict()
    converted = {}
    for name, tensor in target.items():
        value = source[name]
        if name.endswith(transpose):
            value = value.t()
        if tensor.shape != value.shape:
            raise ValueError(f"Shape mismatch for {name}")
        converted[name] = value.float().contiguous()
    if not torch.equal(converted["transformer.wte.weight"], converted["lm_head.weight"]):
        raise ValueError("Pretrained GPT-2 must have a tied embedding/output head")
    model.load_state_dict(converted, strict=True)


def build_model(config, *, model_config=None, initialize=True):
    if model_config is None:
        layers, heads, width = MODEL_SIZES[config.model]
        cfg = ModelConfig(n_layer=layers, n_head=heads, n_embd=width,
                          vocab_size=256 if config.synthetic else 50257,
                          n_positions=128 if config.model == "tiny" else 1024,
                          dropout=config.dropout)
    else:
        cfg = ModelConfig(**model_config)
    model = GPT2(cfg, QuantSpec(config.weight_format, config.block_size),
                 quantize_embeddings=config.quantize_embeddings,
                 gradient_checkpointing=config.gradient_checkpointing)
    model.set_weight_format(model.spec, config.layer_formats)
    model.initialization_info = {"kind": config.init, "model": config.model,
                                  "requested_revision": config.model_revision}
    if initialize and config.init == "pretrained":
        from transformers import GPT2LMHeadModel
        source = GPT2LMHeadModel.from_pretrained(
            f"openai-community/{config.model}", revision=config.model_revision,
            cache_dir=str(Path(config.cache_dir) / "hf"),
            local_files_only=config.local_files_only, use_safetensors=True,
            torch_dtype=torch.float32, attn_implementation="eager")
        copy_hf_weights(model, source)
        model.initialization_info["resolved_revision"] = getattr(source.config, "_commit_hash", None)
        del source
    return model
