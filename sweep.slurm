#!/usr/bin/env bash
#SBATCH --job-name=goal-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --output=goal-sweep-%j.out
#
# Full precision goal sweep on one GPU. Run check_server.sh in a dev session first.
# Submit from the project directory, with your cluster's partition and account:
#   sbatch -p PARTITION -A ACCOUNT --gres=gpu:1 sweep.slurm
#   sbatch -p PARTITION -A ACCOUNT sweep.slurm      # sites that reject --gres, such as TACC
# If the job reaches its time limit, submit it again: finished goals are kept.
# Arguments after sweep.slurm go to sweep_goals.py, for example: --bit-goals 6 8
#
# Optional environment variables, with the same values as for check_server.sh:
#   SERVER_MODULES    Modules to load, such as "python/3.11"
#   VENV_DIR          Default: .venv-server in this project
#   CACHE_ROOT        Default: .benchmark-cache in this project
#   OUTPUT_DIR        Default: runs/goal-sweep
#   EVAL_BATCH_SIZE   Default: 16
#   DEVICE            Default: cuda
set -Eeuo pipefail
trap 'printf "\nSweep stopped at line %s. See the error above.\n" "$LINENO" >&2' ERR

# Slurm runs a copy of this file from elsewhere, so its own path is no use in a job.
cd "${SWEEP_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [[ ! -f sweep_goals.py ]]; then
    printf 'Submit this job from the project directory (now in %s).\n' "$PWD" >&2
    exit 1
fi
if [[ -n ${SERVER_MODULES:-} ]]; then
    read -r -a modules <<< "$SERVER_MODULES"
    set +eu  # module functions are not always safe under strict mode
    module load "${modules[@]}"
    set -eu
fi
unset PYTHONPATH  # Python modules can set this, which would override the environment
VENV_DIR="${VENV_DIR:-$PWD/.venv-server}"
CACHE_ROOT="${CACHE_ROOT:-$PWD/.benchmark-cache}"
DEVICE="${DEVICE:-cuda}"
PYTHON="$VENV_DIR/bin/python"
if [[ ! -e $PYTHON && -e $VENV_DIR/Scripts/python.exe ]]; then
    PYTHON="$VENV_DIR/Scripts/python.exe"  # Windows venv layout
fi
if [[ ! -x $PYTHON ]]; then
    printf 'No environment at %s. Run check_server.sh first.\n' "$VENV_DIR" >&2
    exit 1
fi
export HF_HOME="$CACHE_ROOT/huggingface" MPLCONFIGDIR="$CACHE_ROOT/matplotlib" PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR"

printf 'Host: %s | Job: %s | Started: %s\n' "$(hostname)" "${SLURM_JOB_ID:-none}" "$(date)"
if [[ $DEVICE == cuda* ]]; then
    "$PYTHON" -c 'import sys, torch
if not torch.cuda.is_available():
    sys.exit("No GPU is visible. Check the partition, and add --gres=gpu:1 if your site needs it.")
print(f"PyTorch {torch.__version__} | {torch.cuda.get_device_name()}")'
fi
# check_server.sh has already downloaded everything, so no network is needed.
"$PYTHON" sweep_goals.py --device "$DEVICE" --local-files-only \
    --cache-dir "$CACHE_ROOT/tokens" --eval-batch-size "${EVAL_BATCH_SIZE:-16}" \
    --output "${OUTPUT_DIR:-runs/goal-sweep}" "$@"
printf 'Finished: %s\n' "$(date)"
