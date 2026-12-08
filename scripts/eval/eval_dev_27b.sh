#!/bin/bash
#SBATCH --job-name=aletheia_eval_27b
#SBATCH --account=aip-gidelgau
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=h100:4
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Dev-eval over the 22 gemma/qwen datasets (Nemotron has its own job). On the
# 4x H100 allocation, device_map="auto" spreads each 27B over the GPUs.
# Run from the repo root; `mkdir -p logs` once before the first submit.
#
#   sbatch scripts/eval/eval_dev_27b.sh --unsteered      # pre-artifact baseline / ablation arm
#   sbatch scripts/eval/eval_dev_27b.sh                  # steered (artifacts in submission/artifacts/)
#
# Extra flags pass straight through to tools/eval_dev.py (--strategy, --limit,
# --coefficient, ...). Per-dataset stage outputs are cached in dev_data/cache/,
# so resubmitting after a timeout resumes where it stopped.

module load gcc python/3.12 arrow/24 cuda
set -euo pipefail

# Persistent venv on $SCRATCH; no-op if it already exists. (bash explicitly —
# exec bits don't survive every transfer to the cluster)
bash scripts/eval/config_env.sh

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

source "$SCRATCH/aletheia-eval-env/bin/activate"
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

# -------------- Actual command --------------
# --keep 1: stage A finishes for every dataset before stage B starts, so the
# organism and the judge never need to share the GPU.
srun python tools/eval_dev.py --backend local --keep 1 \
    --datasets gemma-3-27b-it,Qwen3.5-27B "$@"
