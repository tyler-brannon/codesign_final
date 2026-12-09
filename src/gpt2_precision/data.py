"""Separate WikiText split streams, cached uint32 tokens, and masked windows."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .windows import Window, evaluation_windows

SPLITS = ("train", "validation", "test")


def local_rows(path, limit=0):
    """Stream text lines and preserve original newline bytes when rejoined."""
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for index, line in enumerate(handle):
            if limit and index >= limit:
                break
            yield line


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_data(config):
    """Return memory-mapped token arrays and a reproducibility manifest.

    max_*_tokens limit use AFTER preparation. max_train_rows limits text before
    tokenization. joined matches the HF WikiText '\n\n'.join(text) convention;
    line_eos trades comparable preprocessing for bounded preprocessing memory.
    """
    if config.synthetic:
        arrays = {}
        for i, split in enumerate(SPLITS):
            size = config.synthetic_train_tokens if split == "train" else config.synthetic_eval_tokens
            arrays[split] = ((np.arange(size, dtype=np.uint32) + config.seed % 256 + i * 37) % 256).astype("<u4")
        return _limit_and_describe(arrays, config, {"kind": "synthetic", "protocol": "cyclic_tokens"})

    identity = {"schema": 1, "dataset": config.dataset, "revision": config.dataset_revision,
                "tokenizer": config.tokenizer, "tokenizer_revision": config.tokenizer_revision,
                "tokenization": config.tokenization, "max_train_rows": config.max_train_rows}
    if config.local_data_dir:
        local = Path(config.local_data_dir)
        identity["local_files"] = {s: file_sha256(local / f"{s}.txt") for s in SPLITS}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    cache = Path(config.cache_dir) / "tokens" / key
    manifest_path = cache / "manifest.json"
    if not manifest_path.exists():
        if config.local_files_only and not config.local_data_dir:
            raise FileNotFoundError("Prepared tokens are not cached. Run prepare online first, "
                                    "or supply --local-data-dir with a cached tokenizer.")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config.tokenizer,
            revision=config.tokenizer_revision, cache_dir=str(Path(config.cache_dir) / "hf"),
            local_files_only=config.local_files_only, use_fast=True)
        if len(tokenizer) != 50257 or tokenizer.eos_token_id != 50256:
            raise ValueError("Use the standard GPT-2 tokenizer with 50,257 tokens and EOS 50256")
        # This tokenizer is used on entire streams, which are windowed afterwards.
        tokenizer.model_max_length = 10 ** 12
        raw = None
        if not config.local_data_dir:
            from datasets import load_dataset
            raw = load_dataset("Salesforce/wikitext", config.dataset,
                  revision=config.dataset_revision, cache_dir=str(Path(config.cache_dir) / "hf"))
        cache.mkdir(parents=True, exist_ok=True)
        metadata = {"kind": "local_text" if config.local_data_dir else "wikitext",
                    "identity": identity, "protocol": config.tokenization,
                    "tokenizer_resolved_revision": tokenizer.init_kwargs.get("_commit_hash"),
                    "splits": {}}
        for split in SPLITS:
            if config.local_data_dir:
                rows = local_rows(Path(config.local_data_dir) / f"{split}.txt",
                                  config.max_train_rows if split == "train" else 0)
                joiner = ""  # local joined mode preserves file text
            else:
                selected = raw[split]
                if config.max_train_rows and split == "train":
                    selected = selected.select(range(min(len(selected), config.max_train_rows)))
                rows = selected["text"] if config.tokenization == "joined" else (r["text"] for r in selected)
                joiner = "\n\n"
            print(f"Preparing {split}: {config.tokenization} tokenization", flush=True)
            destination = cache / f"{split}.bin"
            temporary = cache / f"{split}.{os.getpid()}.tmp"
            with temporary.open("wb") as file:
                if config.tokenization == "joined":
                    text = joiner.join(rows)
                    ids = tokenizer.encode(text, add_special_tokens=False)
                    np.asarray(ids, dtype="<u4").tofile(file)
                    del text, ids
                else:
                    for row in rows:
                        if row.strip():
                            ids = tokenizer.encode(row, add_special_tokens=False) + [tokenizer.eos_token_id]
                            np.asarray(ids, dtype="<u4").tofile(file)
            temporary.replace(destination)
            metadata["splits"][split] = {"tokens": destination.stat().st_size // 4,
                "sha256": file_sha256(destination),
                "dataset_fingerprint": getattr(raw[split], "_fingerprint", None) if raw else None}
        temporary = manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        temporary.replace(manifest_path)
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    arrays = {}
    for split in SPLITS:
        path = cache / f"{split}.bin"
        expected = metadata["splits"][split]
        if path.stat().st_size != expected["tokens"] * 4 or file_sha256(path) != expected["sha256"]:
            raise ValueError(f"Token cache failed its integrity check: {path}")
        if expected["tokens"] < 2:
            raise ValueError(f"{split} needs at least two tokens")
        arrays[split] = np.memmap(path, mode="r", dtype="<u4")
    metadata["cache_path"] = str(cache.resolve())
    return _limit_and_describe(arrays, config, metadata)


def _limit_and_describe(arrays, config, metadata):
    used = {}
    for split in SPLITS:
        limit = config.max_train_tokens if split == "train" else config.max_eval_tokens
        if limit:
            arrays[split] = arrays[split][:limit]
        if len(arrays[split]) < 2:
            raise ValueError(f"{split} needs at least two tokens")
        # Digest the selected portion, without duplicating an entire token stream.
        digest = hashlib.sha256()
        for start in range(0, len(arrays[split]), 2 ** 20):
            digest.update(arrays[split][start:start + 2 ** 20].tobytes())
        used[split] = {"tokens": len(arrays[split]), "target_tokens": len(arrays[split]) - 1,
                       "sha256": digest.hexdigest()}
    return arrays, {**metadata, "used": used}


class TokenWindows(Dataset):
    def __init__(self, tokens, context_length, *, eval_stride=None):
        if len(tokens) < 2 or context_length < 1:
            raise ValueError("At least two tokens and a positive context length are required")
        self.tokens = tokens
        self.context_length = context_length
        self.windows = (list(evaluation_windows(len(tokens), context_length, eval_stride))
                        if eval_stride is not None else None)

    def __len__(self):
        return len(self.windows) if self.windows is not None else (len(self.tokens) - 2) // self.context_length + 1

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.windows is None:
            start = index * self.context_length
            window = Window(start, min(start + self.context_length, len(self.tokens) - 1))
        else:
            window = self.windows[index]
        length = window.end - window.start
        x = torch.zeros(self.context_length, dtype=torch.long)
        labels = torch.full((self.context_length,), -100, dtype=torch.long)
        x[:length] = torch.from_numpy(np.array(self.tokens[window.start:window.end], dtype=np.int64))
        labels[:length] = torch.from_numpy(np.array(self.tokens[window.start + 1:window.end + 1], dtype=np.int64))
        labels[:window.ignore] = -100
        return x, labels
