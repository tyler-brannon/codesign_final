#!/usr/bin/env bash
# Run from any directory; keep this script beside pyproject.toml.
set -Eeuo pipefail
trap 'printf "\nGPU run stopped at line %s. See the error above.\n" "$LINENO" >&2' ERR

if [[ ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: bash run_gpu.sh [--setup-only]

Builds a CUDA environment, checks it on the GPU, searches for a per-tensor
precision mix for pretrained GPT-2, and times the packed result. Works on
Linux and in Git Bash on Windows, for any GPU that PyTorch supports with BF16,
including H100 and RTX 4070. --setup-only stops after the checks.

If the chosen Python already has a CUDA build of PyTorch >= 2.6, the new
environment reuses it. Otherwise PyTorch is installed from TORCH_INDEX_URL.
FP6 and FP4 reduce weight memory; matrix arithmetic stays in COMPUTE.

Optional environment variables (paths may be absolute):
  PYTHON_BIN        Python 3.10-3.13; otherwise selects a compatible one
  DEVICE            cuda (default) or cuda:N
  GOAL              Search goal; default: --max-loss-increase 0.01
                    alternative: --target-bits 6
  COMPUTE           Arithmetic for the timing step: amp_fp16 (default), amp_bf16, fp32
  EVAL_BATCH_SIZE   4 (default); increase it on an H100, for example to 32
  MAX_EVAL_TOKENS   0 (default) evaluates the full test split
  VENV_DIR          Environment directory; default: .venv-gpu
  CACHE_ROOT        Cache directory; default: .benchmark-cache in this project
  OUTPUT_DIR        Fresh output directory; default: unique directory under runs/
  TORCH_INDEX_URL   Default: https://download.pytorch.org/whl/cu126
HELP
    exit 0
fi
if (( $# > 1 )) || [[ $# == 1 && $1 != --setup-only ]]; then
    printf 'Unknown argument. Use --help.\n' >&2
    exit 2
fi

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
compatible_python() {
    "$1" -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 13)))' 2>/dev/null
}
if [[ -z ${PYTHON_BIN:-} ]]; then
    for candidate in python3.11 python3.12 python3.13 python3.10 python3 python; do
        if command -v "$candidate" >/dev/null 2>&1 && compatible_python "$candidate"; then
            PYTHON_BIN="$(command -v "$candidate")"
            break
        fi
    done
fi
if [[ -z ${PYTHON_BIN:-} ]] || ! compatible_python "$PYTHON_BIN"; then
    printf 'Python 3.10-3.13 is required. Install/load it and set PYTHON_BIN.\n' >&2
    exit 1
fi

DEVICE="${DEVICE:-cuda}"
VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv-gpu}"
CACHE_ROOT="${CACHE_ROOT:-$PROJECT_DIR/.benchmark-cache}"
mkdir -p "$CACHE_ROOT"
CACHE_ROOT="$(cd "$CACHE_ROOT" && pwd)"
export HF_HOME="$CACHE_ROOT/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_XET_CACHE="$HF_HOME/xet"
export PIP_CACHE_DIR="$CACHE_ROOT/pip"
export PYTHONUNBUFFERED=1

has_cuda_torch() {
    "$1" -c 'import sys, torch
sys.exit(not (torch.cuda.is_available() and tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 6)))' 2>/dev/null
}
if [[ ! -e $VENV_DIR ]]; then
    if has_cuda_torch "$PYTHON_BIN"; then
        printf 'Reusing the CUDA PyTorch of %s\n' "$PYTHON_BIN"
        "$PYTHON_BIN" -m venv --system-site-packages "$VENV_DIR"
    else
        "$PYTHON_BIN" -m venv "$VENV_DIR"
    fi
fi
PYTHON="$VENV_DIR/bin/python"
if [[ ! -e $PYTHON && -e $VENV_DIR/Scripts/python.exe ]]; then
    PYTHON="$VENV_DIR/Scripts/python.exe"  # Windows venv layout
fi
if ! has_cuda_torch "$PYTHON"; then
    "$PYTHON" -m pip install 'torch>=2.6,<3' --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"
fi
"$PYTHON" -m pip install --quiet -e '.[test]'

"$PYTHON" - "$DEVICE" <<'PY'
import sys
import torch
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot use CUDA. Check nvidia-smi, then try a TORCH_INDEX_URL for your driver.")
device = torch.device(sys.argv[1])
info = torch.cuda.get_device_properties(device)
print(f"PyTorch {torch.__version__} | {info.name} | {info.total_memory / 2**30:.0f} GiB | BF16: {torch.cuda.is_bf16_supported()}")
x = torch.randn(64, 64, device=device)  # fails here if this build lacks kernels for the GPU
(x.bfloat16() @ x.bfloat16()).sum().item()
PY
"$PYTHON" -m pytest -q
if [[ ${1:-} == --setup-only ]]; then
    printf '\nGPU environment ready: %s\n' "$PYTHON"
    exit 0
fi

if [[ -n ${OUTPUT_DIR:-} ]]; then
    if [[ -e $OUTPUT_DIR ]]; then
        printf 'OUTPUT_DIR already exists; choose a fresh directory.\n' >&2
        exit 1
    fi
else
    mkdir -p runs
    OUTPUT_DIR="$(mktemp -d "$PROJECT_DIR/runs/gpu-$(date +%Y%m%d-%H%M%S)-XXXXXX")"
fi
read -r -a goal <<< "${GOAL:---max-loss-increase 0.01}"
"$PYTHON" -m gpt2_precision search --config configs/wikitext2.yaml "${goal[@]}" \
    --device "$DEVICE" --cache-dir "$CACHE_ROOT/tokens" \
    --eval-batch-size "${EVAL_BATCH_SIZE:-4}" --max-eval-tokens "${MAX_EVAL_TOKENS:-0}" \
    --output "$OUTPUT_DIR"
"$PYTHON" -m gpt2_precision bench --checkpoint "$OUTPUT_DIR/weights.packed.pt" \
    --device "$DEVICE" --compute "${COMPUTE:-amp_fp16}" --eval-batch-size "${EVAL_BATCH_SIZE:-4}" \
    --output "$OUTPUT_DIR/bench.json"
printf '\nComplete.\nPolicy: %s/policy.yaml\nReport: %s/search.json\nTiming: %s/bench.json\n' \
    "$OUTPUT_DIR" "$OUTPUT_DIR" "$OUTPUT_DIR"
