#!/usr/bin/env bash
# Run from any directory; keep this script beside pyproject.toml.
set -Eeuo pipefail
trap 'printf "\nMixed-precision run stopped at line %s. See the error above.\n" "$LINENO" >&2' ERR

if [[ ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: bash run_mixed.sh

Evaluates pretrained GPT-2 with the per-layer weight formats in a config file,
then saves evaluation.json and a PNG/PDF comparison with an FP16 baseline. Run
run_benchmark.sh once first: this script reuses its virtual environment and
caches, and its fp16 results are the baseline. Defaults to CPU and a 4,096-token
WikiText-2 test sample. FP8 is simulated weight quantization.

Optional environment variables (paths may be absolute):
  CONFIG            YAML config; default: configs/mixed_example.yaml
  DEVICE            cpu (default), cuda, or cuda:N
  MAX_EVAL_TOKENS   4096 (default); 0 evaluates the full test split
  VENV_DIR          Environment directory; default: .venv-benchmark
  CACHE_ROOT        Cache directory; default: .benchmark-cache in this project
  OUTPUT_DIR        Fresh output directory; default: unique directory under runs/
  BASELINE_DIR      Format directory to compare with, such as runs/RUN/fp16;
                    default: newest runs/precision-*/fp16 scoring the same data

Examples:
  bash run_mixed.sh
  CONFIG=configs/my_policy.yaml bash run_mixed.sh
  MAX_EVAL_TOKENS=0 DEVICE=cuda bash run_mixed.sh
HELP
    exit 0
fi
if (( $# )); then
    printf 'Unknown argument. Use --help.\n' >&2
    exit 2
fi

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

CONFIG="${CONFIG:-configs/mixed_example.yaml}"
if [[ ! -f $CONFIG ]]; then
    printf 'Config not found: %s\n' "$CONFIG" >&2
    exit 1
fi
DEVICE="${DEVICE:-cpu}"
MAX_EVAL_TOKENS="${MAX_EVAL_TOKENS:-4096}"
if [[ ! $MAX_EVAL_TOKENS =~ ^(0|[2-9]|[1-9][0-9]+)$ ]]; then
    printf 'MAX_EVAL_TOKENS must be 0 (full split) or an integer >= 2.\n' >&2
    exit 1
fi

VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv-benchmark}"
PYTHON="$VENV_DIR/bin/python"
if [[ ! -e $PYTHON && -e $VENV_DIR/Scripts/python.exe ]]; then
    PYTHON="$VENV_DIR/Scripts/python.exe"  # Windows venv layout
fi
if [[ ! -x $PYTHON ]] || ! "$PYTHON" -c 'import gpt2_precision, torch' 2>/dev/null; then
    printf 'No working environment at %s. Run run_benchmark.sh first.\n' "$VENV_DIR" >&2
    exit 1
fi

CACHE_ROOT="${CACHE_ROOT:-$PROJECT_DIR/.benchmark-cache}"
mkdir -p "$CACHE_ROOT"
CACHE_ROOT="$(cd "$CACHE_ROOT" && pwd)"
# Override home-directory cache defaults, including inherited HF settings.
export HF_HOME="$CACHE_ROOT/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_XET_CACHE="$HF_HOME/xet"
export PYTHONUNBUFFERED=1

if [[ -n ${OUTPUT_DIR:-} ]]; then
    if [[ -e $OUTPUT_DIR ]]; then
        printf 'OUTPUT_DIR already exists; choose a fresh directory.\n' >&2
        exit 1
    fi
    mkdir -p "$OUTPUT_DIR"
else
    mkdir -p runs
    OUTPUT_DIR="$(mktemp -d "$PROJECT_DIR/runs/mixed-$(date +%Y%m%d-%H%M%S)-XXXXXX")"
fi
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
exec > >(tee "$OUTPUT_DIR/run.log") 2>&1
printf 'Config: %s\nDevice: %s\nOutput: %s\n\n' "$CONFIG" "$DEVICE" "$OUTPUT_DIR"
cp "$CONFIG" "$OUTPUT_DIR/config.yaml"

"$PYTHON" -m gpt2_precision evaluate \
    --config "$CONFIG" \
    --device "$DEVICE" \
    --cache-dir "$CACHE_ROOT/tokens" \
    --max-eval-tokens "$MAX_EVAL_TOKENS" \
    --output "$OUTPUT_DIR"
printf '\nComplete.\nResults: %s/evaluation.json\n' "$OUTPUT_DIR"

# A failed chart must not lose the evaluation, so warn instead of stopping.
if [[ -n ${BASELINE_DIR:-} ]]; then
    baselines=("$BASELINE_DIR")
else
    mapfile -t baselines < <(ls -td runs/precision-*/fp16 2>/dev/null || true)
fi
plot_error="No baseline found in runs/precision-*/fp16."
for baseline in "${baselines[@]}"; do
    if plot_error="$("$PYTHON" plot_mixed.py "$OUTPUT_DIR" "$baseline" 2>&1 >/dev/null)"; then
        printf 'Baseline: %s\nPNG: %s/mixed_comparison.png\nPDF: %s/mixed_comparison.pdf\n' \
            "$baseline" "$OUTPUT_DIR" "$OUTPUT_DIR"
        exit 0
    fi
done
printf '\nNo chart created: %s\n' "${plot_error##*$'\n'}"
printf 'Use a baseline with the same settings, for example a run_benchmark.sh run\nwith the same MAX_EVAL_TOKENS and DEVICE.\n'
