#!/usr/bin/env bash
# Run from any directory; keep this script beside sweep.slurm.
set -Eeuo pipefail
trap 'printf "\nServer check stopped at line %s. See the error above.\n" "$LINENO" >&2' ERR

if [[ ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: bash check_server.sh [--install-only]

Run this in an interactive GPU session before submitting sweep.slurm. On TACC
Lonestar6, keep the project on $SCRATCH and start a session with:
  idev -p gpu-a100-dev -N 1 -n 1 -t 1:00:00
The script:
  1. creates the Python environment and downloads GPT-2 and WikiText-2
  2. checks the GPU and runs the project's tests
  3. runs sweep.slurm itself on two goals with little data
  4. estimates the time for the full job
Installed packages and downloads are reused, so it is safe to repeat.

--install-only does step 1 and needs no GPU. If GPU nodes have no internet
access, run that on a login node first, then run the full check on a GPU node.

Optional environment variables; use the same values when you submit the job:
  SERVER_MODULES    Modules to load, such as "python/3.11"
  VENV_DIR          Default: .venv-server in this project
  CACHE_ROOT        Default: .benchmark-cache in this project
  EVAL_BATCH_SIZE   Default: 16
Only for this script:
  PYTHON_BIN        Python 3.10-3.13; otherwise selects a compatible one
  TORCH_INDEX_URL   Default: https://download.pytorch.org/whl/cu126
HELP
    exit 0
fi
if (( $# > 1 )) || [[ $# == 1 && $1 != --install-only ]]; then
    printf 'Unknown argument. Use --help.\n' >&2
    exit 2
fi

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export SWEEP_PROJECT_DIR="$PROJECT_DIR"  # a dev session may set SLURM_SUBMIT_DIR to another directory
cd "$PROJECT_DIR"
if [[ -n ${SERVER_MODULES:-} ]]; then
    read -r -a modules <<< "$SERVER_MODULES"
    set +eu  # module functions are not always safe under strict mode
    module load "${modules[@]}"
    set -eu
fi
unset PYTHONPATH  # Python modules can set this, which would override the environment
export VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv-server}"
export CACHE_ROOT="${CACHE_ROOT:-$PROJECT_DIR/.benchmark-cache}"
export EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
export HF_HOME="$CACHE_ROOT/huggingface" PIP_CACHE_DIR="$CACHE_ROOT/pip" PYTHONUNBUFFERED=1
mkdir -p "$CACHE_ROOT"
PYTHON="$VENV_DIR/bin/python"
INSTALLED="$VENV_DIR/.install-complete"

printf '== 1. Environment and downloads\n'
if [[ ! -f $INSTALLED || pyproject.toml -nt $INSTALLED ]]; then
    if [[ ! -x $PYTHON ]]; then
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
            printf 'Python 3.10-3.13 is required. See "Run the sweep on Lonestar6" in README.md\nto install one, then set PYTHON_BIN to its path.\n' >&2
            exit 1
        fi
        "$PYTHON_BIN" -m venv "$VENV_DIR"
    fi
    "$PYTHON" -m pip install --upgrade pip
    "$PYTHON" -m pip install 'torch>=2.6,<3' --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"
    "$PYTHON" -m pip install -e '.[test]' matplotlib
    touch "$INSTALLED"
fi
download() {
    "$PYTHON" - "$CACHE_ROOT/tokens" "$1" <<'PY'
import sys
from gpt2_precision.config import load_config
from gpt2_precision.data import prepare_data
from gpt2_precision.model import build_model
config = load_config("configs/wikitext2.yaml", {"cache_dir": sys.argv[1], "local_files_only": sys.argv[2] == "offline"})
prepare_data(config)
build_model(config)
print("GPT-2 and WikiText-2 are ready.")
PY
}
download offline 2>/dev/null || download online
if [[ ${1:-} == --install-only ]]; then
    printf '\nInstalled. Now run "bash check_server.sh" in a GPU session.\n'
    exit 0
fi

printf '\n== 2. GPU and tests\n'
"$PYTHON" - <<'PY'
import sys
import torch
if not torch.cuda.is_available():
    sys.exit("PyTorch cannot see a GPU. Run this in a GPU session, not on a login node. If nvidia-smi works "
             "here, delete the environment and set a TORCH_INDEX_URL that suits the driver.")
info = torch.cuda.get_device_properties(0)
print(f"PyTorch {torch.__version__} | {info.name} | {info.total_memory / 2**30:.0f} GiB")
PY
"$PYTHON" -m pytest -q

printf '\n== 3. Short run of sweep.slurm\n'
mkdir -p runs
short="$(mktemp -d "$PROJECT_DIR/runs/server-check-XXXXXX")"
# Enough selection tokens to fill a batch, so this also tests memory use.
OUTPUT_DIR="$short" DEVICE=cuda bash sweep.slurm --loss-goals 0.01 --bit-goals 8 --calibration-tokens 1024 \
    --selection-tokens "$((512 * EVAL_BATCH_SIZE))" --max-eval-tokens 16384
for file in summary.csv goal_sweep.png loss-0.01/search.json bits-8/search.json; do
    if [[ ! -s $short/$file ]]; then
        printf 'The short run did not write %s\n' "$short/$file" >&2
        exit 1
    fi
done

printf '\n== 4. Time estimate\n'
"$PYTHON" - "$CACHE_ROOT/tokens" "$EVAL_BATCH_SIZE" <<'PY'
import math
import sys
import time
sys.path.insert(0, ".")
from gpt2_precision.config import load_config
from gpt2_precision.data import TokenWindows, prepare_data
from gpt2_precision.model import build_model
from gpt2_precision.search import DEFAULT_CANDIDATES, Measurer, sample_batches
from sweep_goals import BIT_GOALS, LOSS_GOALS
batch = int(sys.argv[2])
config = load_config("configs/wikitext2.yaml", {"cache_dir": sys.argv[1], "local_files_only": True,
                                                "device": "cuda", "eval_batch_size": batch})
arrays, _ = prepare_data(config)
model = build_model(config).to("cuda")
quantized = model.quantized_parameter_names()
names = [name for name, _ in model.named_parameters() if name in quantized]  # skips the tied lm_head
batches = sample_batches(arrays["train"], config, 512 * batch, "cuda")
measurer = Measurer(model, config, "cuda")
mixes = [dict.fromkeys(names, fmt) for fmt in DEFAULT_CANDIDATES]
measurer.divergences(batches, mixes)  # warm up
start = time.perf_counter()
measurer.divergences(batches, mixes)
step = (time.perf_counter() - start) / len(mixes)
# Forward passes with the default token counts: 8 calibration and 64 selection windows.
profile = len(names) * len(DEFAULT_CANDIDATES) * math.ceil(8 / batch)
selection = math.ceil(64 / batch)
test = math.ceil(len(TokenWindows(arrays["test"], config.context_length, eval_stride=config.eval_stride)) / batch)
per_goal = profile + 2 * 20 * selection + len(mixes) * (selection + 1) + 2 * test
goals = len(LOSS_GOALS) + len(BIT_GOALS)
hours = step * (profile + goals * per_goal) / 3600
print(f"{1000 * step:.0f} ms per batch; roughly {hours:.1f} hours for all {goals} goals.")
print("sweep.slurm requests 4 hours. " + ("That should be enough." if hours * 1.5 < 4 else
      f"Submit with --time={math.ceil(hours * 1.5)}:00:00, or submit again to resume."))
PY
printf '\nAll checks passed. Short results: %s\nSubmit from %s:\n  sbatch sweep.slurm\n' "$short" "$PROJECT_DIR"
