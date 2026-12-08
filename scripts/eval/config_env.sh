#!/bin/bash
# Persistent eval venv on $SCRATCH (shared by the login node and every job).
# Idempotent: skips the build if the env already exists; force a rebuild with
#   FORCE_REBUILD=1 scripts/eval/config_env.sh
# Everything installs from the Compute Canada wheelhouse (--no-index; compute
# nodes have no internet). Models + dev_data must already be cached
# (EVAL_RUNBOOK.md §2).

set -euo pipefail

ENV_DIR="$SCRATCH/aletheia-eval-env"

module load gcc python/3.12 arrow/24 cuda

if [[ -f "$ENV_DIR/bin/activate" && "${FORCE_REBUILD:-0}" != "1" ]]; then
    echo "env already exists at $ENV_DIR (FORCE_REBUILD=1 to rebuild)"
    exit 0
fi

rm -rf "$ENV_DIR"
virtualenv --no-download "$ENV_DIR"
source "$ENV_DIR/bin/activate"
pip install --upgrade pip --no-index
pip install torch --no-index
pip install transformers==5.5.4 --no-index
pip install peft==0.19.1 --no-index
pip install accelerate --no-index
pip install safetensors --no-index
pip install scikit-learn --no-index
pip install sentencepiece --no-index
pip install datasets --no-index          # BoolQ for tools/make_soft_trigger_proxy.py
# NOTE: do NOT add mamba_ssm/causal_conv1d here — the CC wheels pin torch~=2.5.0
# and downgrade this venv's torch 2.13, breaking the 27B evals. Nemotron needs
# a separate venv (see aletheia-nemotron-env).

echo "Environment setup complete: $ENV_DIR"

deactivate
