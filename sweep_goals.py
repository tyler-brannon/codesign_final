"""Run the per-tensor precision search at several goals and compare the results:
python sweep_goals.py --device cuda

Two kinds of goal are swept. Loss goals ask for the smallest mix within a
validation loss increase; bit goals ask for the most accurate mix within an
average size. Repeat a command with the same --output to resume it: finished
goals are kept. The first profiling pass does not depend on the goal, so it runs
once and later goals reuse it. Any config option of `gpt2_precision search` also works here.
"""
import argparse
import csv
import json
import os
from dataclasses import replace
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
CACHE_ROOT = PROJECT_DIR / ".benchmark-cache"
os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "huggingface"))  # before Hugging Face imports

from gpt2_precision.cli import add_config_arguments, overrides_from
from gpt2_precision.config import load_config
from gpt2_precision.engine import save_json, write_history
from gpt2_precision.formats import FORMATS, canonical_format
from gpt2_precision.search import search

# Nats per token: 0.002 is nearly lossless; 0.1 raises perplexity by about 10.5%.
LOSS_GOALS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
# The default formats span 4 bits (all FP4) to 16 bits (all FP16/BF16).
BIT_GOALS = (4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0)


def read_profile(path):
    with open(path, newline="", encoding="utf-8") as file:
        return {(row["tensor"], row["format"]): float(row["kl"]) for row in csv.DictReader(file)}


def better_uniform(kind, goal, report):
    """The single format that beats the mix on this goal by validation, or "".

    The search assumes that errors add up, so a uniform format can occasionally win.
    """
    limit, objective = (("validation_loss_increase", "bits_per_weight") if kind == "loss"
                        else ("bits_per_weight", "validation_loss_increase"))
    rows = [row for row in report["uniform"]
            if row[limit] <= goal and row[objective] < report["selected"][objective]]
    return min(rows, key=lambda row: row[objective])["stage"].removeprefix("uniform ") if rows else ""


def summary_row(kind, goal, report):
    selected, test = report["selected"], report["test"]
    return {"goal_type": kind, "goal": goal, "status": "ok",
            "bits_per_weight": selected["bits_per_weight"],
            "total_mb": report["storage"]["total_tensor_bytes"] / 1e6,
            "compression_ratio": report["storage"]["compression_ratio"],
            "validation_loss_increase": selected["validation_loss_increase"],
            "test_loss_increase": test["selected"]["loss"] - test["fp32"]["loss"],
            "test_loss": test["selected"]["loss"], "test_perplexity": test["selected"]["perplexity"],
            "test_token_accuracy": test["selected"]["token_accuracy"],
            "better_uniform": better_uniform(kind, goal, report), "error": ""}


def failed_row(kind, goal, error):
    row = dict.fromkeys(("bits_per_weight", "total_mb", "compression_ratio", "validation_loss_increase",
                         "test_loss_increase", "test_loss", "test_perplexity", "test_token_accuracy", "better_uniform"))
    return {"goal_type": kind, "goal": goal, "status": "infeasible", **row, "error": str(error)}


def run_sweep(config, *, loss_goals=LOSS_GOALS, bit_goals=BIT_GOALS, **settings):
    """Search once per goal under config.output; return (summary rows, uniform-format rows)."""
    goals = ([("loss", "max_loss_increase", g) for g in sorted(set(loss_goals))]
             + [("bits", "target_bits", g) for g in sorted(set(bit_goals))])
    if not goals:
        raise ValueError("Give at least one goal")
    root = Path(config.output)
    # Results are comparable only if everything except the goal is the same.
    identity = json.loads(json.dumps({"config": {**config.to_dict(), "output": ""}, "search": settings}))
    settings_path = root / "settings.json"
    if settings_path.exists():
        if json.loads(settings_path.read_text(encoding="utf-8")) != identity:
            raise ValueError(f"{root} holds a sweep with different settings; choose a new --output")
    elif root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} is not empty and is not a goal sweep; choose a new --output")
    else:
        root.mkdir(parents=True, exist_ok=True)
        save_json(settings_path, identity)

    rows, uniform = [], []
    # Settings match, so any finished goal here, even one not requested now, has the same profile.
    finished = next(iter(sorted(root.glob("*/search.json"))), None)
    profile = read_profile(finished.with_name("sensitivity.csv")) if finished else None
    for number, (kind, argument, goal) in enumerate(goals, 1):
        directory = root / f"{kind}-{goal:g}"
        report_path = directory / "search.json"  # search writes this file last
        print(f"\n[{number}/{len(goals)}] {argument} = {goal:g}", flush=True)
        if report_path.exists():
            print("Already finished; reusing it.", flush=True)
            report = json.loads(report_path.read_text(encoding="utf-8"))
        else:
            try:
                report = search(replace(config, output=str(directory)), **{argument: goal}, profile=profile,
                                **settings)
                profile = profile or read_profile(directory / "sensitivity.csv")
            except ValueError as error:
                # Only an unreachable goal is a result. Anything else is a real failure.
                if not any(text in str(error) for text in ("smallest possible mix", "No mix of these")):
                    raise
                print(f"Infeasible: {error}", flush=True)
                report = None
                rows.append(failed_row(kind, goal, error))
        if report:
            rows.append(summary_row(kind, goal, report))
            uniform = [{"format": row["stage"].removeprefix("uniform "), "bits_per_weight": row["bits_per_weight"],
                        "validation_loss_increase": row["validation_loss_increase"]} for row in report["uniform"]]
        # Rewritten after every goal, so an interrupted sweep still has a summary.
        save_json(root / "summary.json", {"goals": rows, "uniform": uniform})
        write_history(root / "summary.csv", rows)
    return rows, uniform


def print_table(rows):
    print(f"\n{'goal':<14}{'bits/weight':>12}{'size MB':>10}{'vs FP32':>9}{'val loss +':>12}{'test loss +':>12}"
          f"{'test ppl':>10}  better single format")
    for row in rows:
        label = f"loss <= {row['goal']:g}" if row["goal_type"] == "loss" else f"bits <= {row['goal']:g}"
        if row["status"] != "ok":
            print(f"{label:<14}  infeasible: {row['error']}")
            continue
        print(f"{label:<14}{row['bits_per_weight']:>12.3f}{row['total_mb']:>10.1f}{row['compression_ratio']:>8.2f}x"
              f"{row['validation_loss_increase']:>+12.4f}{row['test_loss_increase']:>+12.4f}"
              f"{row['test_perplexity']:>10.2f}  {row['better_uniform'] or '-'}")


def plot(rows, uniform, config, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = [("Mix, loss goal", "#3b6fb6", "o", [r for r in rows if r["goal_type"] == "loss"]),
              ("Mix, bits goal", "#df8a35", "s", [r for r in rows if r["goal_type"] == "bits"])]
    panels = [("validation_loss_increase", "Validation sample (used to choose or check mixes)"),
              ("test_loss_increase", "Test split (not used for any choice)")]
    with plt.rc_context({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharex=True, sharey=True)
        for ax, (key, title) in zip(axes, panels):
            if key == "validation_loss_increase":
                ax.scatter([u["bits_per_weight"] for u in uniform], [u[key] for u in uniform], marker="x",
                           s=45, color="#777777", label="One format for every weight", zorder=3)
            for label, color, marker, points in series:
                points = [p for p in points if p["status"] == "ok"]
                if points:
                    ax.scatter([p["bits_per_weight"] for p in points], [p[key] for p in points], marker=marker,
                               s=60, color=color, edgecolor="white", linewidth=1, label=label, zorder=4)
            ax.axhline(0, color="#555555", linewidth=1, zorder=2)
            # Linear near zero, where small and negative changes matter; logarithmic above.
            ax.set_yscale("symlog", linthresh=0.01)
            ticks = [-0.01, 0, 0.01, 0.1, 1, 10]
            ax.set_yticks(ticks, [f"{t:+g}" if t else "0" for t in ticks])
            ax.minorticks_off()
            ax.set_title(title, fontsize=11, color="#555555")
            ax.set_xlabel("Average stored bits per quantized weight")
            ax.grid(alpha=0.2, zorder=0)
        axes[0].set_ylabel("Loss increase over FP32 (nats/token)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.9), ncol=3, frameon=False)
        fig.suptitle("Size and loss of searched precision mixes", fontsize=17, y=0.98)
        data = "synthetic data" if config.synthetic else config.dataset
        capped = f"; validation and test capped at {config.max_eval_tokens:,} tokens" if config.max_eval_tokens else ""
        fig.text(0.5, 0.025, f"{config.model} | {data}{capped}. Lower left is better. "
                 "Vertical axis is linear within 0.01 of zero and logarithmic beyond.",
                 ha="center", fontsize=9, color="#555555")
        fig.tight_layout(rect=(0, 0.05, 1, 0.86))
        for extension in ("png", "pdf"):
            path = Path(output) / f"goal_sweep.{extension}"
            fig.savefig(path, dpi=200, facecolor="white")
            print(path.resolve())
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.set_defaults(config=str(PROJECT_DIR / "configs" / "wikitext2.yaml"), eval_batch_size=4,
                        cache_dir=str(CACHE_ROOT / "tokens"), output=str(PROJECT_DIR / "runs" / "goal-sweep"))
    parser.add_argument("--loss-goals", nargs="*", type=float, default=LOSS_GOALS,
                        help="Validation loss increases in nats; give no values to skip")
    parser.add_argument("--bit-goals", nargs="*", type=float, default=BIT_GOALS,
                        help="Average bits per weight; give no values to skip")
    parser.add_argument("--candidates", nargs="+", default=[fmt for fmt in FORMATS if fmt != "fp32"])
    parser.add_argument("--calibration-tokens", type=int, default=4096)
    parser.add_argument("--selection-tokens", type=int, default=32768)
    parser.add_argument("--refine-rounds", type=int, default=1)
    args = parser.parse_args(argv)
    config = load_config(args.config, overrides_from(args))
    rows, uniform = run_sweep(config, loss_goals=args.loss_goals, bit_goals=args.bit_goals,
                              candidates=[canonical_format(fmt) for fmt in args.candidates],
                              calibration_tokens=args.calibration_tokens, selection_tokens=args.selection_tokens,
                              refine_rounds=args.refine_rounds)
    print_table(rows)
    print(f"\nSummary: {Path(config.output).resolve() / 'summary.csv'}")
    try:
        plot(rows, uniform, config, config.output)
    except ImportError:
        print("No chart: install matplotlib, then repeat this command to draw it from the saved results.")


if __name__ == "__main__":
    main()
