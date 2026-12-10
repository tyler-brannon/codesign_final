"""Choose one weight format per tensor from measured output error.

1. Profile: quantize one tensor at a time and measure KL(FP32 || quantized) of
   the next-token distribution on training windows.
2. Solve: if those errors add up, the best assignment for a byte budget is a
   multiple-choice knapsack. pareto_frontier solves it exactly for all budgets.
3. Check: errors do not add up exactly, so measure real mixes on validation
   windows, then profile again around the chosen mix and re-solve.

The result is optimal for the additive model, not proven optimal for the network.
"""
from collections import Counter
from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
import yaml

from .config import TrainConfig
from .data import TokenWindows, prepare_data
from .engine import (autocast_context, batch_statistics, configure_runtime, evaluate, load_checkpoint,
                     make_loader, resolve_device, save_json, write_history)
from .export import export_packed
from .formats import FORMATS, QuantSpec, canonical_format
from .model import build_model
from .quantization import pack_weight, packed_bytes

DEFAULT_CANDIDATES = tuple(fmt for fmt in FORMATS if fmt != "fp32")


class Frontier:
    """Every Pareto-optimal (bytes, error) total, with the choices that reach it."""

    def __init__(self, costs, errors, steps):
        self.costs, self.errors, self._steps = costs, errors, steps

    def __len__(self):
        return len(self.costs)

    def choices(self, index):
        """Option index per item for one frontier point."""
        result = []
        for options, parents in reversed(self._steps):
            result.append(int(options[index]))
            index = parents[index]
        return result[::-1]

    def within(self, budget):
        """Lowest-error point that costs at most budget, or None."""
        index = int(np.searchsorted(self.costs, budget, side="right")) - 1
        return index if index >= 0 else None


def pareto_frontier(costs, errors):
    """Exact multiple-choice knapsack for all budgets at once.

    costs[i][j] (integers) and errors[i][j] describe option j of item i; exactly
    one option is taken per item and both totals are sums. A partial total that
    another one matches or beats on cost and error can never lead to a better
    result, so dropping it loses nothing. Non-finite errors are never chosen.
    """
    total_cost, total_error, steps = np.zeros(1, dtype=np.int64), np.zeros(1), []
    for cost, error in zip(costs, errors, strict=True):
        cost, error = np.asarray(cost, dtype=np.int64), np.asarray(error, dtype=np.float64)
        allowed = np.flatnonzero(np.isfinite(error))
        if not len(allowed):
            raise ValueError("An item has no option with a finite error")
        all_costs = (total_cost[:, None] + cost[allowed]).reshape(-1)
        all_errors = (total_error[:, None] + error[allowed]).reshape(-1)
        order = np.lexsort((all_errors, all_costs))
        best_before = np.minimum.accumulate(np.concatenate(([np.inf], all_errors[order][:-1])))
        keep = order[all_errors[order] < best_before]
        total_cost, total_error = all_costs[keep], all_errors[keep]
        steps.append((allowed[keep % len(allowed)].astype(np.int16), (keep // len(allowed)).astype(np.int32)))
    return Frontier(total_cost, total_error, steps)


def sample_batches(tokens, config, count, device):
    """About count tokens in full windows spread evenly over one split."""
    dataset = TokenWindows(tokens, config.context_length)
    full = max(1, (len(tokens) - 1) // config.context_length)
    wanted = min(full, math.ceil(count / config.context_length))
    items = [dataset[int(i)] for i in np.linspace(0, full - 1, wanted)]
    return [tuple(torch.stack(part).to(device) for part in zip(*items[i:i + config.eval_batch_size]))
            for i in range(0, len(items), config.eval_batch_size)]


class Measurer:
    """Runs assignments through the same quantized forward pass as evaluation."""

    def __init__(self, model, config, device):
        self.model, self.config, self.device = model.eval(), config, device

    def logits(self, x, assignment):
        self.model.set_weight_format(QuantSpec("fp32", self.config.block_size), assignment)
        with autocast_context(self.config, self.device):
            return self.model(x).float()

    @torch.inference_mode()
    def divergences(self, batches, assignments, progress=None):
        """Mean KL(FP32 || assignment) in nats per scored token, for each assignment."""
        totals, tokens = np.zeros(len(assignments)), 0
        for number, (x, labels) in enumerate(batches, 1):
            valid = labels != -100
            reference = F.log_softmax(self.logits(x, {})[valid], dim=-1)
            tokens += len(reference)
            # Accumulate on the device: one transfer per batch, not one per assignment.
            sums = [F.kl_div(F.log_softmax(self.logits(x, a)[valid], dim=-1), reference,
                             reduction="none", log_target=True).sum(-1).double().sum() for a in assignments]
            totals += torch.stack(sums).cpu().numpy()
            if progress:
                print(f"{progress}: batch {number}/{len(batches)}", flush=True)
        return totals / tokens

    @torch.inference_mode()
    def loss(self, batches, assignment):
        total = count = 0
        for x, labels in batches:
            loss, n, _ = batch_statistics(self.logits(x, assignment), labels)
            total, count = total + loss.item(), count + n
        return total / count


def smallest_passing(frontier, measure, limit):
    """Bisect for a small frontier point whose measured value is <= limit, or None.

    Assumes measurements fall as size grows; noise can make the result slightly
    larger than necessary, but the returned point itself was always measured.
    """
    low, high = 0, len(frontier) - 1
    if not measure(high) <= limit:
        return None
    while low < high:
        middle = (low + high) // 2
        if measure(middle) <= limit:
            high = middle
        else:
            low = middle + 1
    return high


def format_table(assignment):
    """Readable layer -> format map, one row per transformer block."""
    parts = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")
    lines = [f"{name.split('.')[1]:<6}{fmt}" for name, fmt in assignment.items() if ".h." not in name]
    lines.append(f"{'block':<6}" + "".join(f"{part:<17}" for part in parts))
    for block in range(sum(name.endswith(parts[0] + ".weight") for name in assignment)):
        lines.append(f"{block:<6}" + "".join(f"{assignment[f'transformer.h.{block}.{part}.weight']:<17}"
                                             for part in parts))
    return "\n".join(line.rstrip() for line in lines)


def search(config, *, checkpoint_path=None, candidates=DEFAULT_CANDIDATES, max_loss_increase=None,
           target_bits=None, calibration_tokens=4096, selection_tokens=32768, refine_rounds=1, profile=None):
    """Find, verify, and export a per-tensor format assignment.

    Give one goal: max_loss_increase (nats/token on validation; minimize size)
    or target_bits (average stored bits per quantized weight; minimize error).
    profile maps (tensor, format) to the KL in an earlier sensitivity.csv. It skips
    the first profiling pass, and is valid only if all settings but the goal match.
    """
    if (max_loss_increase is None) == (target_bits is None):
        raise ValueError("Give exactly one of max_loss_increase and target_bits")
    goal = max_loss_increase if target_bits is None else target_bits
    if not math.isfinite(goal) or goal <= 0:
        raise ValueError("The search goal must be a positive number")
    if min(calibration_tokens, selection_tokens) < 1 or refine_rounds < 0:
        raise ValueError("Token counts must be positive and refine_rounds nonnegative")
    candidates = list(dict.fromkeys(canonical_format(fmt) for fmt in candidates))
    output = Path(config.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Search output {output} is not empty; choose a new --output")

    device = resolve_device(config.device)
    configure_runtime(config, device)
    if checkpoint_path:
        saved = load_checkpoint(checkpoint_path)
        config = replace(config, **{key: saved["config"][key] for key in ("model", "init", "synthetic")}).validate()
        model = build_model(config, model_config=saved["model_config"], initialize=False)
        model.load_state_dict(saved["model"], strict=True)
    else:
        model = build_model(config)
    model.to(device)
    arrays, manifest = prepare_data(config)
    calibration = sample_batches(arrays["train"], config, calibration_tokens, device)
    selection = sample_batches(arrays["validation"], config, selection_tokens, device)
    measurer = Measurer(model, config, device)

    # named_parameters skips the tied lm_head alias, so wte is costed once.
    weights = {name: p for name, p in model.named_parameters() if name in model.quantized_parameter_names()}
    names = list(weights)
    count = sum(p.numel() for p in weights.values())
    costs = [[packed_bytes(pack_weight(p, QuantSpec(fmt, config.block_size))) for fmt in candidates]
             for p in weights.values()]

    def size_of(assignment):
        return sum(row[candidates.index(assignment[name])] for name, row in zip(names, costs))

    def solve(base, label):
        """Profile every single-tensor change to base, then solve the additive model."""
        trials = [{**base, name: fmt} for name in names for fmt in candidates]
        measured = measurer.divergences(calibration, trials, progress=label).reshape(len(names), -1)
        if base:  # errors relative to the mix, so its own choices score zero
            measured = measured - np.array([row[candidates.index(base[name])]
                                            for name, row in zip(names, measured)])[:, None]
        return measured, pareto_frontier(costs, measured)

    def assignment_at(frontier, index):
        return {name: candidates[j] for name, j in zip(names, frontier.choices(index))}

    baseline = measurer.loss(selection, {})

    def loss_increase(assignment):
        return measurer.loss(selection, assignment) - baseline

    budget = None if target_bits is None else math.floor(target_bits * count / 8)

    def select(frontier):
        if budget is not None:
            index = frontier.within(budget)
            if index is None:
                raise ValueError(f"{target_bits} bits/weight is below the smallest possible mix "
                                 f"({8 * frontier.costs[0] / count:.3f})")
        else:
            index = smallest_passing(frontier, lambda i: loss_increase(assignment_at(frontier, i)),
                                     max_loss_increase)
        return None if index is None else assignment_at(frontier, index)

    def summarize(assignment, stage):
        row = {"stage": stage, "bytes": size_of(assignment), "bits_per_weight": 8 * size_of(assignment) / count,
               "calibration_kl": float(measurer.divergences(calibration, [assignment])[0]),
               "validation_loss_increase": loss_increase(assignment)}
        print(f"{stage}: {row['bits_per_weight']:.3f} bits/weight, calibration KL {row['calibration_kl']:.5f}, "
              f"validation loss {row['validation_loss_increase']:+.5f}", flush=True)
        return row

    if profile is None:
        sensitivity, frontier = solve({}, "profile")
    else:
        sensitivity = np.array([[profile[name, fmt] for fmt in candidates] for name in names])
        frontier = pareto_frontier(costs, sensitivity)
    best = select(frontier)
    if best is None:
        raise ValueError("No mix of these candidates meets max_loss_increase; add fp32 or relax the limit")
    result = summarize(best, "additive")
    result["predicted_kl"] = float(sum(row[candidates.index(best[n])] for n, row in zip(names, sensitivity)))
    stages = [result]
    key = "bytes" if target_bits is None else "calibration_kl"
    for number in range(1, refine_rounds + 1):
        trial = select(solve(best, f"refine {number}")[1])
        if trial is None or trial == best:
            break
        row = summarize(trial, f"refine {number}")
        stages.append(row)
        if row[key] >= result[key]:
            break
        best, result = trial, row

    uniform = [summarize(dict.fromkeys(names, fmt), f"uniform {fmt}") for fmt in candidates]
    # Test data is used only now, after every choice is final.
    test_loader = make_loader(arrays["test"], config, training=False)
    model.set_weight_format(QuantSpec("fp32", config.block_size))
    test = {"fp32": evaluate(model, test_loader, config, device)}
    policy = replace(config, weight_format=Counter(best.values()).most_common(1)[0][0], layer_formats=best,
                     output=str(output / "train")).validate()
    model.set_weight_format(QuantSpec(policy.weight_format, policy.block_size), best)
    test["selected"] = evaluate(model, test_loader, config, device)

    output.mkdir(parents=True, exist_ok=True)
    storage = export_packed(model, policy, output / "weights.packed.pt",
                            source_epoch=saved["epoch"] if checkpoint_path else None)
    (output / "policy.yaml").write_text(yaml.safe_dump(policy.to_dict(), sort_keys=False), encoding="utf-8")
    write_history(output / "sensitivity.csv", [
        {"tensor": name, "format": fmt, "bytes": cost, "kl": float(kl)}
        for name, cost_row, kl_row in zip(names, costs, sensitivity)
        for fmt, cost, kl in zip(candidates, cost_row, kl_row)])
    report = {"goal": {"max_loss_increase": max_loss_increase, "target_bits": target_bits},
              "candidates": candidates, "assignment": best, "selected": result, "stages": stages,
              "uniform": uniform, "test": test, "storage": storage, "checkpoint": checkpoint_path,
              "model": config.model, "compute": config.compute, "block_size": config.block_size,
              "calibration_tokens": sum(int((y != -100).sum()) for _, y in calibration),
              "selection_tokens": sum(int((y != -100).sum()) for _, y in selection),
              "frontier_points": len(frontier), "data_used": manifest["used"]}
    save_json(output / "search.json", report)
    print(format_table(best), flush=True)
    return report
