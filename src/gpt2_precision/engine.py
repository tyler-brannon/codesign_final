"""Single-device training, token-weighted metrics, and epoch-boundary resume."""
from contextlib import nullcontext
from dataclasses import replace
from itertools import islice
import csv
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .config import TrainConfig
from .data import TokenWindows, prepare_data
from .export import export_packed, load_packed
from .formats import QuantSpec
from .model import build_model


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_checkpoint(path, state):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("kind") != "gpt2_precision_checkpoint" or state.get("version") != 1:
        raise ValueError("Not a supported gpt2-precision checkpoint")
    return state


def resolve_device(name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Supported devices are CPU and CUDA")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; use --device cpu")
        if device.index is None:  # set_device rejects a bare "cuda"
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    return device


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_runtime(config, device):
    if config.compute == "amp_fp16" and device.type != "cuda":
        raise ValueError("amp_fp16 requires CUDA; use fp32 on CPU")
    if config.compute == "amp_bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA device does not support BF16")
    if config.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(config.deterministic)
    torch.backends.cuda.matmul.allow_tf32 = config.allow_tf32
    torch.backends.cudnn.allow_tf32 = config.allow_tf32
    torch.set_float32_matmul_precision("high" if config.allow_tf32 else "highest")
    seed_all(config.seed)


def autocast_context(config, device):
    if config.compute == "fp32":
        return nullcontext()
    return torch.autocast(device_type=device.type,
                         dtype=torch.float16 if config.compute == "amp_fp16" else torch.bfloat16)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def make_loader(tokens, config, *, training, epoch=0):
    dataset = TokenWindows(tokens, config.context_length,
                           eval_stride=None if training else config.eval_stride)
    generator = torch.Generator().manual_seed(config.seed + epoch)
    return DataLoader(dataset, batch_size=config.batch_size if training else config.eval_batch_size,
                      shuffle=training, drop_last=False, num_workers=config.workers,
                      generator=generator, pin_memory=config.device.startswith("cuda"))


def batch_statistics(logits, labels):
    """Labels are already shifted by the dataset; do not shift a second time."""
    loss_sum = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1),
                               ignore_index=-100, reduction="sum")
    valid = labels != -100
    correct = ((logits.detach().argmax(dim=-1) == labels) & valid).sum().item()
    return loss_sum, int(valid.sum().item()), int(correct)


def finish_metrics(loss_sum, tokens, correct, seconds):
    if tokens < 1:
        raise ValueError("No target tokens were scored")
    loss = loss_sum / tokens
    if not math.isfinite(loss):
        raise FloatingPointError("Non-finite token loss")
    perplexity = math.exp(loss) if loss < math.log(float.fromhex("0x1.fffffffffffffp+1023")) else None
    return {"loss": loss, "perplexity": perplexity, "perplexity_overflow": perplexity is None,
            "token_accuracy": 100.0 * correct / tokens, "target_tokens": tokens,
            "seconds": seconds, "tokens_per_second": tokens / max(seconds, 1e-9)}


@torch.inference_mode()
def evaluate(model, loader, config, device):
    model.eval()
    loss_sum = 0.0
    tokens = correct = 0
    synchronize(device)
    started = time.perf_counter()
    for x, labels in loader:
        x, labels = x.to(device), labels.to(device)
        with autocast_context(config, device):
            logits = model(x)
        loss, n, hits = batch_statistics(logits, labels)
        loss_sum += loss.item()
        tokens += n
        correct += hits
    synchronize(device)
    return finish_metrics(loss_sum, tokens, correct, time.perf_counter() - started)


def learning_rate(config, step, total_steps):
    warmup = min(config.warmup_steps, max(0, total_steps - 1))
    if step < warmup:
        return config.lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup - 1))
    return config.min_lr + (config.lr - config.min_lr) * (1 + math.cos(math.pi * progress)) / 2


def optimizer_for(model, config):
    # model.parameters() deduplicates the tied embedding/output parameter.
    decay, other = [], []
    for param in model.parameters():
        (decay if param.ndim >= 2 else other).append(param)
    return torch.optim.AdamW([{"params": decay, "weight_decay": config.weight_decay},
                             {"params": other, "weight_decay": 0.0}], lr=config.lr)


def train_epoch(model, loader, config, device, optimizer, scaler, step, total_steps):
    model.train()
    loss_sum = 0.0
    tokens = correct = skipped = 0
    synchronize(device)
    started = time.perf_counter()
    batches = iter(loader)
    while step < total_steps:
        group = list(islice(batches, config.grad_accum_steps))
        if not group:
            break
        group_tokens = sum(int((labels != -100).sum()) for _, labels in group)
        optimizer.zero_grad(set_to_none=True)
        rate = learning_rate(config, step, total_steps)
        for param_group in optimizer.param_groups:
            param_group["lr"] = rate
        for x, labels in group:
            x, labels = x.to(device), labels.to(device)
            with autocast_context(config, device):
                logits = model(x)
            loss, count, hits = batch_statistics(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss; lower LR or use FP32 compute")
            # Token-weighted normalization handles partial batches/groups exactly.
            scaler.scale(loss / group_tokens).backward()
            loss_sum += loss.detach().item()
            tokens += count
            correct += hits
            del logits, loss
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip or float("inf"),
                                       error_if_nonfinite=not scaler.is_enabled())
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped += int(scaler.get_scale() < old_scale)
        step += 1
        if step % config.log_every == 0 or step == total_steps:
            print(f"step={step}/{total_steps} train_loss={loss_sum / tokens:.4f} lr={rate:.3g}", flush=True)
    synchronize(device)
    metrics = finish_metrics(loss_sum, tokens, correct, time.perf_counter() - started)
    metrics["skipped_optimizer_steps"] = skipped
    return metrics, step


def rng_state():
    return {"torch": torch.get_rng_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Exact resume requires the same CUDA device count")
        torch.cuda.set_rng_state_all(state["cuda"])


def write_history(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def environment_info(device):
    return {"python": platform.python_version(), "pytorch": str(torch.__version__),
            "cuda_runtime": torch.version.cuda, "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()}


def train(config, *, resume=None, stop_after_epochs=None):
    config.validate()
    output = Path(config.output)
    previous = load_checkpoint(resume) if resume else None
    if previous is not None:
        if "optimizer" not in previous:
            raise ValueError("Resume needs last.pt, which includes optimizer and RNG state")
        allowed = {"output", "cache_dir", "local_data_dir", "local_files_only", "device", "workers", "log_every"}
        differences = [k for k, v in config.to_dict().items() if k not in allowed and v != previous["config"].get(k, {})]
        if differences:
            raise ValueError(f"Resume cannot change training/data/precision schedule: {differences}")
    elif any((output / f).exists() for f in ("config.json", "last.pt", "best.pt", "summary.json")):
        raise FileExistsError(f"Run exists at {output}; use --resume or choose a new --output")
    output.mkdir(parents=True, exist_ok=True)
    if previous is not None:
        best_source = Path(resume).parent / "best.pt"
        if not best_source.exists():
            raise FileNotFoundError("Keep best.pt next to last.pt when resuming")
        saved_best = load_checkpoint(best_source)
        if (saved_best["epoch"] != previous["best_epoch"]
                or saved_best["data_used"] != previous["data_used"]
                or saved_best["model_config"] != previous["model_config"]
                or saved_best["validation"]["loss"] != previous["best_val_loss"]
                or any(saved_best["config"][k] != previous["config"][k]
                       for k in previous["config"] if k not in allowed)):
            raise ValueError("best.pt does not match the resumed run's saved validation winner")
        del saved_best
        if output.resolve() != Path(resume).parent.resolve():
            if any((output / f).exists() for f in ("config.json", "last.pt", "best.pt", "summary.json")):
                raise FileExistsError("Resume destination must be a fresh output directory")
    device = resolve_device(config.device)
    configure_runtime(config, device)
    arrays, manifest = prepare_data(config)
    if previous and previous["data_used"] != manifest["used"]:
        raise ValueError("Resume token streams differ from the saved checkpoint")
    model = build_model(config, model_config=previous["model_config"] if previous else None,
                        initialize=previous is None).to(device)
    initialization = previous["initialization"] if previous else model.initialization_info
    optimizer = optimizer_for(model, config)
    scaler = torch.amp.GradScaler("cuda", enabled=config.compute == "amp_fp16")
    steps_per_epoch = math.ceil(len(make_loader(arrays["train"], config, training=True)) / config.grad_accum_steps)
    total_steps = config.epochs * steps_per_epoch
    if config.max_steps:
        total_steps = min(total_steps, config.max_steps)
    start_epoch = step = 0
    best_loss, best_epoch, history = float("inf"), None, []
    seed_all(config.seed)  # independent of dataset loading/pretrained import side effects
    if previous:
        if previous["total_steps"] != total_steps:
            raise ValueError("Resume changed the total optimizer-step schedule")
        model.load_state_dict(previous["model"], strict=True)
        optimizer.load_state_dict(previous["optimizer"])
        scaler.load_state_dict(previous["scaler"])
        start_epoch, step = previous["epoch"], previous["step"]
        best_loss, best_epoch = previous["best_val_loss"], previous["best_epoch"]
        history = previous["history"]
        restore_rng(previous["rng"])
        if output.resolve() != Path(resume).parent.resolve():
            shutil.copy2(best_source, output / "best.pt")
            shutil.copy2(resume, output / "last.pt")
    save_json(output / "config.json", config.to_dict())
    save_json(output / "data.json", manifest)
    save_json(output / "environment.json", environment_info(device))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start_epoch, config.epochs):
        if step >= total_steps:
            break
        training, step = train_epoch(model, make_loader(arrays["train"], config, training=True, epoch=epoch),
                                    config, device, optimizer, scaler, step, total_steps)
        validation = evaluate(model, make_loader(arrays["validation"], config, training=False), config, device)
        if validation["target_tokens"] != len(arrays["validation"]) - 1:
            raise AssertionError("Validation target coverage mismatch")
        row = {"epoch": epoch + 1, "step": step, "lr": optimizer.param_groups[0]["lr"],
               "train_loss": training["loss"], "train_perplexity": training["perplexity"],
               "train_token_accuracy": training["token_accuracy"], "train_target_tokens": training["target_tokens"],
               "train_seconds": training["seconds"], "skipped_steps": training["skipped_optimizer_steps"],
               "val_loss": validation["loss"], "val_perplexity": validation["perplexity"],
               "val_token_accuracy": validation["token_accuracy"]}
        history.append(row)
        base = {"kind": "gpt2_precision_checkpoint", "version": 1,
                "config": config.to_dict(), "model_config": model.config.to_dict(),
                "model": model.state_dict(), "epoch": epoch + 1, "step": step,
                "data_used": manifest["used"], "initialization": initialization}
        if validation["loss"] < best_loss:
            best_loss, best_epoch = validation["loss"], epoch + 1
            save_checkpoint(output / "best.pt", {**base, "validation": validation})
        save_checkpoint(output / "last.pt", {**base, "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "rng": rng_state(), "history": history,
            "best_val_loss": best_loss, "best_epoch": best_epoch, "total_steps": total_steps})
        write_history(output / "history.csv", history)
        print(f"epoch={epoch + 1} val_loss={validation['loss']:.4f} "
              f"val_perplexity={validation['perplexity']} token_accuracy={validation['token_accuracy']:.2f}%", flush=True)
        if stop_after_epochs and epoch + 1 >= stop_after_epochs and step < total_steps:
            return {"status": "paused", "epoch": epoch + 1, "step": step}
    best = load_checkpoint(output / "best.pt")
    model.load_state_dict(best["model"], strict=True)
    test = evaluate(model, make_loader(arrays["test"], config, training=False), config, device)
    if test["target_tokens"] != len(arrays["test"]) - 1:
        raise AssertionError("Test target coverage mismatch")
    storage = export_packed(model, config, output / "weights.packed.pt", source_epoch=best["epoch"])
    summary = {"status": "complete", "data_kind": manifest["kind"], "dataset": config.dataset,
        "model": config.model, "initialization": initialization, "weight_format": config.weight_format,
        "layer_formats": config.layer_formats,
        "block_size": config.block_size, "quantize_embeddings": config.quantize_embeddings,
        "compute": config.compute, "selection": "minimum_validation_loss", "selected_epoch": best["epoch"],
        "best_validation": best["validation"], "test": test, "storage": storage,
        "data_used": manifest["used"], "tokenization": manifest["protocol"],
        "context_length": config.context_length, "eval_stride": config.eval_stride,
        "optimizer_step_attempts": step, "skipped_optimizer_steps": sum(r["skipped_steps"] for r in history),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
    save_json(output / "summary.json", summary)
    print(json.dumps({"test": test, "selected_epoch": best["epoch"]}, indent=2), flush=True)
    return summary


def evaluate_run(config=None, *, checkpoint_path=None, packed=False, overrides=None, split="test",
                 keep_packed=False):
    if keep_packed and not packed:
        raise ValueError("--keep-packed needs --packed")
    if split not in ("validation", "test"):
        raise ValueError("Evaluation split must be validation or test")
    if checkpoint_path:
        if keep_packed:
            from .runtime import load_runtime  # runtime imports this module
            model, stored_config = load_runtime(checkpoint_path, "cpu")
        elif packed:
            model, stored_config, _ = load_packed(checkpoint_path)
        else:
            artifact = load_checkpoint(checkpoint_path)
            stored_config = TrainConfig(**artifact["config"]).validate()
            model = build_model(stored_config, model_config=artifact["model_config"], initialize=False)
            model.load_state_dict(artifact["model"], strict=True)
        if packed and overrides and any(k in overrides for k in ("weight_format", "layer_formats", "block_size",
                                                                 "quantize_embeddings")):
            raise ValueError("Packed weights already have a fixed format; re-export a master checkpoint instead")
        config = replace(stored_config, **(overrides or {})).validate()
        if not packed:
            model.quantize_embeddings = config.quantize_embeddings
            model.set_weight_format(QuantSpec(config.weight_format, config.block_size), config.layer_formats)
    elif packed:
        raise ValueError("--packed needs --checkpoint")
    elif config is None:
        raise ValueError("A config or checkpoint is required")
    device = resolve_device(config.device)
    configure_runtime(config, device)
    if not checkpoint_path:
        model = build_model(config)
    arrays, manifest = prepare_data(config)
    if config.context_length > model.config.n_positions:
        raise ValueError("Evaluation context exceeds the checkpoint's model capacity")
    model.to(device)
    metrics = evaluate(model, make_loader(arrays[split], config, training=False), config, device)
    if metrics["target_tokens"] != len(arrays[split]) - 1:
        raise AssertionError("Evaluation target coverage mismatch")
    return {"data_kind": manifest["kind"], "dataset": config.dataset, "model": config.model,
            "weight_format": config.weight_format, "layer_formats": config.layer_formats,
            "compute": config.compute, "split": split, "metrics": metrics, "data_used": manifest["used"][split],
            "tokenization": manifest["protocol"], "context_length": config.context_length,
            "eval_stride": config.eval_stride, "packed": packed, "keep_packed": keep_packed}
