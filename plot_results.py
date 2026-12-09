"""Plot an evaluation-only sweep: python plot_results.py runs/cpu-quick-check."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    rows = json.loads((args.run_dir / "comparison.json").read_text())
    results = [json.loads((args.run_dir / row["weight_format"] / "evaluation.json").read_text())
               for row in rows]
    first = results[0]
    for result in results:
        for key in ("compute", "dataset", "split", "tokenization", "context_length", "eval_stride"):
            if result[key] != first[key]:
                raise ValueError(f"Cannot compare runs with different {key}")
        if result["data_used"] != first["data_used"]:
            raise ValueError("Runs must score the same data")
    config = json.loads((args.run_dir / rows[0]["weight_format"] / "config.json").read_text())
    labels = [r["weight_format"].upper().replace("BLOCK_FP8_", "Block FP8\n") for r in results]
    colors = ["#3b6fb6", "#339688", "#df8a35", "#9b65ad", "#c65767", "#6e7e85"]
    with plt.rc_context({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"}):
        fig, axes = plt.subplots(1, 3, figsize=(13, 5.4))
        panels = [("perplexity", "Perplexity", "Lower is better", ".2f"),
                  ("token_accuracy", "Next-token accuracy (%)", "Higher is better", ".2f"),
                  ("tokens_per_second", "Scored target tokens / second", "Higher is better", ",.0f")]
        for ax, (key, ylabel, direction, precision) in zip(axes, panels):
            values = [r["metrics"][key] for r in results]
            bars = ax.bar(labels, values, color=[colors[i % len(colors)] for i in range(len(values))],
                          width=0.6, zorder=3)
            ax.bar_label(bars, labels=[format(v, precision) for v in values], padding=5)
            ax.set_ylabel(ylabel)
            ax.set_title(direction, fontsize=11, color="#555555")
            ax.set_ylim(0, max(values) * 1.22)
            ax.grid(axis="y", alpha=0.2, zorder=0)
            ax.tick_params(axis="x", length=0)
        fig.suptitle("GPT-2 weight precision: quality and evaluation speed", fontsize=17, y=0.98)
        fig.text(0.5, 0.885,
                 f"{first['dataset']} | {first['split']} | {first['metrics']['target_tokens']:,} scored tokens | "
                 f"{config['device'].upper()} | {first['compute'].upper()} compute\n"
                 f"Context {first['context_length']}, stride {first['eval_stride']} | "
                 f"Block size {config['block_size']} | Pretrained, no fine-tuning",
                 ha="center", va="center", fontsize=10, color="#555555")
        fig.text(0.5, 0.035,
                 "Single capped evaluation per format; no repeated timing or error bars.\n"
                 "FP8 uses simulated weight quantization; throughput includes quantization and metric overhead.",
                 ha="center", fontsize=9, color="#555555")
        fig.tight_layout(rect=(0, 0.12, 1, 0.84), w_pad=2)
        for extension in ("png", "pdf"):
            output = args.run_dir / f"precision_comparison.{extension}"
            fig.savefig(output, dpi=200, facecolor="white")
            print(output.resolve())
        plt.close(fig)


if __name__ == "__main__":
    main()
