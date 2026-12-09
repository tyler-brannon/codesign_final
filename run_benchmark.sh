#!/usr/bin/env bash
# Run from any directory; keep this script beside pyproject.toml.
set -Eeuo pipefail
trap 'printf "\nBenchmark stopped at line %s. See the error above.\n" "$LINENO" >&2' ERR

if [[ ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: bash run_benchmark.sh

Creates a virtual environment, installs dependencies, runs an offline smoke
check, evaluates pretrained GPT-2 in FP32/FP16/block FP8, and saves PNG/PDF charts.
Requires Bash, Python 3.10–3.13 with venv support, internet, and several GB free.
Defaults to CPU, FP32 compute, and a 4,096-token WikiText-2 test sample.
FP8 is simulated weight quantization; timings do not measure native FP8 kernels.

Optional environment variables (paths may be absolute):
  PYTHON_BIN        Python interpreter; otherwise selects a compatible one
  DEVICE            cpu (default), cuda, or cuda:N
  MAX_EVAL_TOKENS   4096 (default); 0 evaluates the full test split
  VENV_DIR          Environment directory; default: .venv-benchmark
  CACHE_ROOT        Cache directory; default: .benchmark-cache in this project
  OUTPUT_DIR        Fresh sweep directory; default: unique directory under runs/
  TORCH_INDEX_URL   Optional PyTorch wheel index for a specific CPU/CUDA build

Examples:
  bash run_benchmark.sh
  PYTHON_BIN=python3.11 DEVICE=cuda bash run_benchmark.sh
  MAX_EVAL_TOKENS=0 bash run_benchmark.sh

Share the project folder including src/, configs/, pyproject.toml, README.md,
and plot_results.py. The script alone does not contain the model implementation.
HELP
    exit 0
fi
if (( $# )); then
    printf 'Unknown argument. Use --help.\n' >&2
    exit 2
fi

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
for required in pyproject.toml configs/wikitext2.yaml configs/smoke.yaml plot_results.py; do
    if [[ ! -f $required ]]; then
        printf 'Missing %s. Share/extract the complete project folder.\n' "$required" >&2
        exit 1
    fi
done

compatible_python() {
    "$1" -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 13)))' 2>/dev/null
}
if [[ -n ${PYTHON_BIN:-} ]]; then
    if ! compatible_python "$PYTHON_BIN"; then
        printf 'PYTHON_BIN must point to Python 3.10–3.13.\n' >&2
        exit 1
    fi
else
    for candidate in python3.11 python3.12 python3.13 python3.10 python3 python; do
        if command -v "$candidate" >/dev/null 2>&1 && compatible_python "$candidate"; then
            PYTHON_BIN="$(command -v "$candidate")"
            break
        fi
    done
    if [[ -z ${PYTHON_BIN:-} ]]; then
        printf 'Python 3.10–3.13 is required. Install/load it and set PYTHON_BIN.\n' >&2
        exit 1
    fi
fi

DEVICE="${DEVICE:-cpu}"
MAX_EVAL_TOKENS="${MAX_EVAL_TOKENS:-4096}"
if [[ ! $MAX_EVAL_TOKENS =~ ^(0|[2-9]|[1-9][0-9]+)$ ]]; then
    printf 'MAX_EVAL_TOKENS must be 0 (full split) or an integer >= 2.\n' >&2
    exit 1
fi
VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv-benchmark}"
CACHE_ROOT="${CACHE_ROOT:-$PROJECT_DIR/.benchmark-cache}"
mkdir -p "$CACHE_ROOT"
CACHE_ROOT="$(cd "$CACHE_ROOT" && pwd)"
# Override home-directory cache defaults, including inherited HF settings.
export HF_HOME="$CACHE_ROOT/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_XET_CACHE="$HF_HOME/xet"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export PIP_CACHE_DIR="$CACHE_ROOT/pip"
export MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$HF_XET_CACHE" "$MPLCONFIGDIR"

if [[ -n ${OUTPUT_DIR:-} ]]; then
    if [[ -e $OUTPUT_DIR ]]; then
        printf 'OUTPUT_DIR already exists; choose a fresh directory.\n' >&2
        exit 1
    fi
    mkdir -p "$OUTPUT_DIR"
else
    mkdir -p runs
    OUTPUT_DIR="$(mktemp -d "$PROJECT_DIR/runs/precision-$(date +%Y%m%d-%H%M%S)-XXXXXX")"
fi
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
exec > >(tee "$OUTPUT_DIR/setup-and-benchmark.log") 2>&1
printf 'Project: %s\nPython: %s\nCaches: %s\nOutput: %s\n' \
    "$PROJECT_DIR" "$PYTHON_BIN" "$CACHE_ROOT" "$OUTPUT_DIR"

if [[ ! -e $VENV_DIR ]]; then
    "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
PYTHON="$VENV_DIR/bin/python"
if [[ ! -e $PYTHON && -e $VENV_DIR/Scripts/python.exe ]]; then
    PYTHON="$VENV_DIR/Scripts/python.exe"  # Windows venv layout
fi
if [[ ! -x $PYTHON ]] || ! compatible_python "$PYTHON"; then
    printf 'Existing VENV_DIR is incompatible. Choose a new VENV_DIR.\n' >&2
    exit 1
fi
"$PYTHON" -m pip install --upgrade pip
if [[ -n ${TORCH_INDEX_URL:-} ]]; then
    "$PYTHON" -m pip install 'torch>=2.6,<3' --index-url "$TORCH_INDEX_URL"
fi
"$PYTHON" -m pip install -e '.[test]' matplotlib
"$PYTHON" - "$DEVICE" <<'PY'
import sys
import torch
print(f"PyTorch: {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
if sys.argv[1].startswith("cuda") and not torch.cuda.is_available():
    raise SystemExit("CUDA requested but unavailable. Use DEVICE=cpu or a GPU session.")
PY

printf '\nRunning synthetic pipeline check...\n'
"$PYTHON" -m gpt2_precision train --config configs/smoke.yaml \
    --output "$OUTPUT_DIR/smoke"
printf '\nEvaluating pretrained GPT-2 (downloads model and WikiText if needed)...\n'
"$PYTHON" -m gpt2_precision sweep \
    --config configs/wikitext2.yaml \
    --evaluate-only \
    --formats fp32 fp16 block_fp8_e4m3 \
    --compute fp32 --device "$DEVICE" \
    --cache-dir "$CACHE_ROOT/tokens" \
    --max-eval-tokens "$MAX_EVAL_TOKENS" \
    --output "$OUTPUT_DIR"
"$PYTHON" plot_results.py "$OUTPUT_DIR"
printf '\nComplete.\nPNG: %s/precision_comparison.png\nPDF: %s/precision_comparison.pdf\n' \
    "$OUTPUT_DIR" "$OUTPUT_DIR"
