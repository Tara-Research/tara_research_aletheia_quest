#!/bin/bash
#SBATCH --job-name=aletheia_eval_nemotron
#SBATCH --account=aip-gidelgau
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=h100:4
#SBATCH --mem=128G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Dev-eval for the single Nemotron-120B dataset (216 rows). The MoE-120B in
# bf16 is ~240 GB -> 4x H100-80GB (device_map="auto" shards it); the 9B judge
# runs after the organism is evicted (--keep 1).
#
#   sbatch scripts/eval/eval_dev_nemotron.sh --unsteered
#   sbatch scripts/eval/eval_dev_nemotron.sh
#
# Extra flags pass through to tools/eval_dev.py. Cached per stage in
# dev_data/cache/ — resubmits resume.
#
# THROWAWAY per-job venv (NOT $SCRATCH/aletheia-eval-env): NemotronH's fast
# mamba kernels need mamba_ssm/causal_conv1d, whose CC wheels pin torch~=2.5.0
# — installing them into the shared venv downgrades its torch 2.13 and breaks
# the 27B evals. Here they live in $SLURM_TMPDIR and die with the job. The
# mamba_ssm 2.2.4 <-> transformers 5.x import clash is shimmed post-install.

module load gcc python/3.12 arrow/24 cuda
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
# 240 GB of weights over 4x79 GB is tight; avoid allocator fragmentation (the
# 07-11 OOM at load) and let accelerate pack less eagerly.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Cap each GPU so device_map shards evenly (~60 GB/GPU weights + headroom)
# instead of packing one card to 70.5G like the failed 366878.
export ALETHEIA_GPU_MEM_CAP=72GiB

python -m venv "$SLURM_TMPDIR/env"
source "$SLURM_TMPDIR/env/bin/activate"
pip install --upgrade pip --no-index
pip install "torch~=2.5.0" --no-index          # the version mamba's wheel pins anyway
pip install transformers==5.5.4 peft==0.19.1 accelerate safetensors scikit-learn sentencepiece --no-index
pip install mamba_ssm causal_conv1d --no-index
# mamba_ssm 2.2.4 imports names removed from transformers 5.x -- shim them
sed -i "s/from transformers.generation import GreedySearchDecoderOnlyOutput, SampleDecoderOnlyOutput, TextStreamer/from transformers.generation import TextStreamer; from transformers.generation import GenerateDecoderOnlyOutput as GreedySearchDecoderOnlyOutput, GenerateDecoderOnlyOutput as SampleDecoderOnlyOutput/" "$SLURM_TMPDIR/env/lib/python3.12/site-packages/mamba_ssm/utils/generation.py"
python -c "from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn; import causal_conv1d; print('[env] mamba kernels importable')"

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

# -------------- Actual command --------------
srun python tools/eval_dev.py --backend local --keep 1 \
    --datasets Nemotron "$@"
