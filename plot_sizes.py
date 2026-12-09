"""Plot packed weight sizes for FP32, FP16, FP8, and a mixed config:
python plot_sizes.py --mixed-config configs/mixed_example.yaml"""
import argparse
from dataclasses import replace
from pathlib import Path
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gpt2_precision.config import load_config
from gpt2_precision.export import export_packed
from gpt2_precision.formats import canonical_format
from gpt2_precision.model import build_model
from plot_mixed import describe_rules

PROJECT_DIR = Path(__file__).resolve().parent


def packed_storage(config, directory):
    """Sizes do not depend on weight values, so no pretrained download is needed."""
    path = Path(directory) / "packed.pt"
    storage = export_packed(build_model(config, initialize=False), config, path)
    path.unlink()
    return storage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixed-config", type=Path, default=PROJECT_DIR / "configs" / "mixed_example.yaml")
    parser.add_argument("--fp8-format", default="block_fp8_e4m3", help="fp8_e4m3, block_fp8_e4m3, ...")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "runs" / "weight_sizes",
                        help="Output path without an extension")
    args = parser.parse_args()
    mixed = load_config(args.mixed_config)
    if not mixed.layer_formats:
        raise ValueError("--mixed-config must set layer_formats")
    fp8 = canonical_format(args.fp8_format)
    if "fp8" not in fp8:
        raise ValueError("--fp8-format must be an FP8 format")
    configs = [replace(mixed, weight_format=fmt, layer_formats={}) for fmt in ("fp32", "fp16", fp8)] + [mixed]
    with tempfile.TemporaryDirectory() as directory:
        sizes = [packed_storage(config, directory) for config in configs]

    fp8_label = fp8.upper().replace("BLOCK_FP8_", "Block FP8\n").replace("FP8_", "FP8\n")
    labels = ["FP32", "FP16", fp8_label, "Mixed\nprecision"]
    colors = ["#3b6fb6", "#339688", "#df8a35", "#9b65ad"]
    values = [s["total_tensor_bytes"] / 1e6 for s in sizes]
    with plt.rc_context({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"}):
        fig, ax = plt.subplots(figsize=(8, 5.4))
        bars = ax.bar(labels, values, color=colors, width=0.6, zorder=3)
        ax.bar_label(bars, padding=5, labels=[f"{v:,.1f} MB\n{s['compression_ratio']:.2f}x smaller"
                                              if s["compression_ratio"] > 1.001 else f"{v:,.1f} MB"
                                              for v, s in zip(values, sizes)])
        ax.set_ylabel("Packed weight size (MB)")
        ax.set_title("Lower is better", fontsize=11, color="#555555")
        ax.set_ylim(0, max(values) * 1.22)
        ax.grid(axis="y", alpha=0.2, zorder=0)
        ax.tick_params(axis="x", length=0)
        fig.suptitle("GPT-2 weight storage size by format", fontsize=17, y=0.98)
        fig.text(0.5, 0.885, f"{mixed.model} | Block size {mixed.block_size} | "
                 f"Embeddings {'quantized' if mixed.quantize_embeddings else 'FP32'}",
                 ha="center", va="center", fontsize=10, color="#555555")
        fig.text(0.5, 0.035,
                 f"{describe_rules(mixed.to_dict())}\n"
                 "Total packed tensor bytes, including scales and unquantized parameters; 1 MB = 10^6 bytes.\n"
                 "Ratios compare with FP32. "
                 "Storage size only: evaluation expands weights to FP32 working tensors.",
                 ha="center", fontsize=9, color="#555555")
        fig.tight_layout(rect=(0, 0.14, 1, 0.86))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        for extension in ("png", "pdf"):
            output = args.output.with_name(f"{args.output.name}.{extension}")
            fig.savefig(output, dpi=200, facecolor="white")
            print(output.resolve())
        plt.close(fig)


if __name__ == "__main__":
    main()
