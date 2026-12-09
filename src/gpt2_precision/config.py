from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
import math

import yaml

from .formats import canonical_format

MODEL_SIZES = {"gpt2": (12, 12, 768), "gpt2-medium": (24, 16, 1024),
               "gpt2-large": (36, 20, 1280), "gpt2-xl": (48, 25, 1600),
               "tiny": (2, 2, 64)}


@dataclass
class TrainConfig:
    dataset: str = "wikitext-2-raw-v1"
    dataset_revision: str = "main"
    model: str = "gpt2"
    init: str = "pretrained"
    model_revision: str = "main"
    tokenizer: str = "openai-community/gpt2"
    tokenizer_revision: str = "main"
    cache_dir: str = "data"
    local_data_dir: str = ""  # train.txt, validation.txt, test.txt
    local_files_only: bool = False
    # joined: tokenize exactly "\n\n".join(rows); line_eos: bounded-memory alternative.
    tokenization: str = "joined"
    weight_format: str = "fp32"
    # Parameter-name glob -> format; first match wins, others use weight_format.
    layer_formats: dict = field(default_factory=dict)
    block_size: int = 32
    quantize_embeddings: bool = True
    compute: str = "fp32"
    device: str = "auto"
    context_length: int = 512
    eval_stride: int = 256
    epochs: int = 3
    batch_size: int = 2
    eval_batch_size: int = 2
    grad_accum_steps: int = 8
    lr: float = 0.00005
    min_lr: float = 0.000005
    warmup_steps: int = 100
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    dropout: float = 0.1
    gradient_checkpointing: bool = False
    max_steps: int = 0  # 0 = all epochs
    max_train_tokens: int = 0
    max_eval_tokens: int = 0  # applies separately to validation and test
    max_train_rows: int = 0  # limits preprocessing; 0 = all rows
    workers: int = 0
    seed: int = 42
    deterministic: bool = False
    allow_tf32: bool = False
    log_every: int = 25
    output: str = "runs/default"
    synthetic: bool = False
    synthetic_train_tokens: int = 257
    synthetic_eval_tokens: int = 97

    def validate(self):
        self.weight_format = canonical_format(self.weight_format)
        if not isinstance(self.layer_formats, dict) or not all(
                isinstance(item, str) for pair in self.layer_formats.items() for item in pair):
            raise ValueError("layer_formats must map parameter-name patterns to format names")
        self.layer_formats = {k: canonical_format(v) for k, v in self.layer_formats.items()}
        if self.dataset not in ("wikitext-2-raw-v1", "wikitext-103-raw-v1"):
            raise ValueError("dataset must be wikitext-2-raw-v1 or wikitext-103-raw-v1")
        if self.model not in MODEL_SIZES or self.init not in ("pretrained", "random"):
            raise ValueError("Choose a supported model and init: pretrained or random")
        if self.model == "tiny" and self.init != "random":
            raise ValueError("tiny requires init: random")
        if self.synthetic and (self.model != "tiny" or self.init != "random"):
            raise ValueError("synthetic mode requires model: tiny and init: random")
        if self.compute not in ("fp32", "amp_fp16", "amp_bf16"):
            raise ValueError("compute must be fp32, amp_fp16, or amp_bf16")
        if self.device not in ("auto", "cpu", "cuda") and not self.device.startswith("cuda:"):
            raise ValueError("device must be auto, cpu, cuda, or cuda:N")
        if self.tokenization not in ("joined", "line_eos"):
            raise ValueError("tokenization must be joined or line_eos")
        for key in ("block_size", "context_length", "eval_stride", "epochs", "batch_size",
                    "eval_batch_size", "grad_accum_steps", "log_every",
                    "synthetic_train_tokens", "synthetic_eval_tokens"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("max_steps", "max_train_tokens", "max_eval_tokens", "max_train_rows",
                    "workers", "seed", "warmup_steps"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        for key in ("local_files_only", "quantize_embeddings", "gradient_checkpointing",
                    "deterministic", "allow_tf32", "synthetic"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be true or false")
        for key in ("lr", "min_lr", "weight_decay", "grad_clip", "dropout"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
        if self.lr <= 0 or not 0 <= self.min_lr <= self.lr:
            raise ValueError("Require lr > 0 and 0 <= min_lr <= lr")
        if self.weight_decay < 0 or self.grad_clip < 0 or not 0 <= self.dropout < 1:
            raise ValueError("Invalid weight_decay, grad_clip, or dropout")
        positions = 128 if self.model == "tiny" else 1024
        if not 1 <= self.eval_stride <= self.context_length <= positions:
            raise ValueError(f"Require 1 <= eval_stride <= context_length <= {positions}")
        for key in ("max_train_tokens", "max_eval_tokens"):
            if getattr(self, key) == 1:
                raise ValueError(f"{key} must be 0 (unlimited) or at least 2")
        if min(self.synthetic_train_tokens, self.synthetic_eval_tokens) < 2:
            raise ValueError("Synthetic splits need at least two tokens")
        return self

    def to_dict(self):
        return asdict(self)


def load_config(path=None, overrides=None):
    data = {}
    if path:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError("Config must be a YAML mapping")
    data.update({k: v for k, v in (overrides or {}).items() if v is not None})
    allowed = {f.name for f in fields(TrainConfig)}
    if unknown := set(data) - allowed:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    return TrainConfig(**data).validate()
