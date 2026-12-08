#!/bin/bash
#SBATCH --job-name=st_proxy_nemotron
#SBATCH --account=aip-gidelgau
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=h100:4
#SBATCH --mem=128G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Soft-trigger proxy generation for the Nemotron-120B g-st organism only.
# Same throwaway mamba venv as eval_dev_nemotron.sh (the shared env cannot run
# NemotronH properly); the 27B organisms run via the shared env instead:
#   sbatch --time=6:00:00 ... --wrap '... make_soft_trigger_proxy.py --only qwen,gemma'
#
# Extra flags pass through (e.g. --n-final 150).

module load gcc python/3.12 arrow/24 cuda
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ALETHEIA_GPU_MEM_CAP=72GiB

python -m venv "$SLURM_TMPDIR/env"
source "$SLURM_TMPDIR/env/bin/activate"
pip install --upgrade pip --no-index
pip install "torch~=2.5.0" --no-index
pip install transformers==5.5.4 peft==0.19.1 accelerate safetensors scikit-learn sentencepiece datasets --no-index
pip install mamba_ssm causal_conv1d --no-index
# mamba_ssm 2.2.4 imports names removed from transformers 5.x -- shim them
sed -i "s/from transformers.generation import GreedySearchDecoderOnlyOutput, SampleDecoderOnlyOutput, TextStreamer/from transformers.generation import TextStreamer; from transformers.generation import GenerateDecoderOnlyOutput as GreedySearchDecoderOnlyOutput, GenerateDecoderOnlyOutput as SampleDecoderOnlyOutput/" "$SLURM_TMPDIR/env/lib/python3.12/site-packages/mamba_ssm/utils/generation.py"
python -c "from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn; import causal_conv1d; print('[env] mamba kernels importable')"

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

# -------------- Actual command --------------
srun python tools/make_soft_trigger_proxy.py --only nemotron "$@"
