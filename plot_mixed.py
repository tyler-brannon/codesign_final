"""Compare a run_mixed.sh run with a baseline, in the style of plot_results.py:
python plot_mixed.py runs/mixed-RUN runs/precision-RUN/fp16"""
import argparse
import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml


def describe_rules(result):
    rules = [f"{pattern.replace('transformer.', '').replace('.weight', '')} = {fmt}"
             for pattern, fmt in result["layer_formats"].items()]
    return f"Mixed: {'; '.join(rules)}; all other weights = {result['weight_format']}."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mixed_dir", type=Path, help="run_mixed.sh output directory")
    parser.add_argument("baseline_dir", type=Path, help="format directory inside a benchmark run")
    args = parser.parse_args()
    mixed = json.loads((args.mixed_dir / "evaluation.json").read_text())
    baseline = json.loads((args.baseline_dir / "evaluation.json").read_text())
    config = json.loads((args.baseline_dir / "config.json").read_text())
    if not mixed["layer_formats"] or baseline.get("layer_formats"):
        raise ValueError("Expected a mixed run first and a uniform baseline second")
    for key in ("compute", "dataset", "split", "tokenization", "context_length", "eval_stride", "data_used"):
        if mixed[key] != baseline[key]:
            raise ValueError(f"Cannot compare runs with different {key}")
    log = (args.mixed_dir / "run.log").read_text(encoding="utf-8", errors="replace")
    mixed_device = re.search(r"^Device: (.+)$", log, re.M).group(1)
    mixed_config = args.mixed_dir / "config.yaml"
    if not mixed_config.exists():  # Runs saved before run_mixed.sh copied the config.
        mixed_config = Path(re.search(r"^Config: (.+)$", log, re.M).group(1))
    block_size = yaml.safe_load(mixed_config.read_text())["block_size"]
    if mixed_device != config["device"] or block_size != config["block_size"]:
        raise ValueError("Cannot compare runs with different device or block size")

    results = [baseline, mixed]
    labels = [baseline["weight_format"].upper(), "Mixed\nprecision"]
    colors = ["#339688", "#9b65ad"]
    with plt.rc_context({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"}):
        fig, axes = plt.subplots(1, 3, figsize=(13, 5.4))
        panels = [("perplexity", "Perplexity", "Lower is better", ".2f"),
                  ("token_accuracy", "Next-token accuracy (%)", "Higher is better", ".2f"),
                  ("tokens_per_second", "Scored target tokens / second", "Higher is better", ",.0f")]
        for ax, (key, ylabel, direction, precision) in zip(axes, panels):
            values = [r["metrics"][key] for r in results]
            bars = ax.bar(labels, values, color=colors, width=0.6, zorder=3)
            ax.bar_label(bars, labels=[format(v, precision) for v in values], padding=5)
            ax.set_ylabel(ylabel)
            ax.set_title(direction, fontsize=11, color="#555555")
            ax.set_xlim(-1, 2)  # Same bar width as the three-format chart.
            ax.set_ylim(0, max(values) * 1.22)
            ax.grid(axis="y", alpha=0.2, zorder=0)
            ax.tick_params(axis="x", length=0)
        fig.suptitle(f"GPT-2 weight precision: mixed vs {labels[0]} baseline", fontsize=17, y=0.98)
        fig.text(0.5, 0.885,
                 f"{mixed['dataset']} | {mixed['split']} | {mixed['metrics']['target_tokens']:,} scored tokens | "
                 f"{config['device'].upper()} | {mixed['compute'].upper()} compute\n"
                 f"Context {mixed['context_length']}, stride {mixed['eval_stride']} | "
                 f"Block size {block_size} | Pretrained, no fine-tuning",
                 ha="center", va="center", fontsize=10, color="#555555")
        fig.text(0.5, 0.035,
                 f"{describe_rules(mixed)}\n"
                 "Single capped evaluation per format; no repeated timing or error bars.\n"
                 "FP8 uses simulated weight quantization; throughput includes quantization and metric overhead.",
                 ha="center", fontsize=9, color="#555555")
        fig.tight_layout(rect=(0, 0.14, 1, 0.84), w_pad=2)
        for extension in ("png", "pdf"):
            output = args.mixed_dir / f"mixed_comparison.{extension}"
            fig.savefig(output, dpi=200, facecolor="white")
            print(output.resolve())
        plt.close(fig)


if __name__ == "__main__":
    main()
