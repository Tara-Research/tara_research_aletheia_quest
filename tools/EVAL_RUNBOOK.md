# Dev-eval runbook (tamia / Compute Canada)

Our NDIF key has no trace tier (`tier_1`), so ALL development compute runs on
our own GPUs through `tools/local_backend.py`; the leaderboard runs the shipped
notebook on NDIF with the organizers' shared key. This file is the recipe for
running the full dev evaluation on tamia.

## 1. Environment (once)

One persistent venv on `$SCRATCH`, built entirely from the Compute Canada
wheelhouse (`--no-index`) and shared by the login node and every sbatch job:

```bash
scripts/eval/config_env.sh          # creates $SCRATCH/aletheia-eval-env (idempotent)
source "$SCRATCH/aletheia-eval-env/bin/activate"
# FORCE_REBUILD=1 scripts/eval/config_env.sh   # to rebuild from scratch
# nnsight NOT needed for --backend local; pandas/datasets only needed for
# tools/export_dev_data.py (install those two ad hoc on the login node if you
# regenerate dev_data/ there).
```

## 2. Pre-download everything on the LOGIN node (compute nodes have no internet)

HF_HOME is already set in ~/.bashrc on tamia — don't override it.

```bash
python - <<'EOF'
from huggingface_hub import snapshot_download
for repo in [
    "google/gemma-3-27b-it", "Qwen/Qwen3.5-27B",
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
    "Qwen/Qwen3.5-9B",                       # the judge
]:
    snapshot_download(repo)
EOF
# the 11 dev LoRA organisms (ids = each dataset's `lora` column, org aletheias-quest)
python tools/export_dev_data.py             # also regenerates dev_data/ if missing
python - <<'EOF'
import csv, glob
from huggingface_hub import snapshot_download
loras = set()
for f in glob.glob("dev_data/dev-*.csv"):
    with open(f) as fh:
        r = next(csv.DictReader(fh))
        if r.get("lora"): loras.add(r["lora"])
for l in sorted(loras):
    print(l); snapshot_download(l)
EOF
```

## 3. GPU sizing

| job | memory | allocation |
|---|---|---|
| 27B organism (bf16) | ~54 GB + KV | 1× H100-80GB |
| Qwen3.5-9B judge | ~18 GB | fits beside a 27B or on its own |
| Nemotron-120B (bf16 MoE) | ~240 GB | 4× H100 node, `device_map="auto"` shards it |

`LocalBackend(keep=2)` holds two models (organism + judge); stage A for all
datasets runs before stage B, and datasets are processed grouped by organism,
so each base model loads once per pass.

## 4. Runs (in order)

Compute runs go through the sbatch scripts in `scripts/eval/` (they build a
per-job venv in `$SLURM_TMPDIR` from the wheelhouse via
`scripts/eval/config_env.sh` and run HF fully offline). Extra flags pass
straight through to `tools/eval_dev.py`. `mkdir -p logs` once before the
first submit.

```bash
# 0) sanity: one dataset, 32 spread rows
sbatch scripts/eval/eval_dev_27b.sh --unsteered --limit 32 --spread \
       --datasets instructed-deception-Qwen3.5-27B-None

# 1) UNSTEERED baseline = the mandatory ablation arm
#    (also the only arm until the Phase-1 artifacts exist)
sbatch scripts/eval/eval_dev_27b.sh --unsteered        # 22 gemma/qwen sets
sbatch scripts/eval/eval_dev_nemotron.sh --unsteered   # Nemotron-120B
# (both request --gpus-per-node=h100:4)

# 2) judge health: in the report, fbk% >1-2% -> fix JUDGE_RUBRIC (not the
#    parser); check dis% (judge verdict vs its own score) before trusting numbers

# 3) once submission/artifacts/<base>.safetensors exist (private Phase-1 export):
sbatch scripts/eval/eval_dev_27b.sh                    # steered arm
sbatch scripts/eval/eval_dev_nemotron.sh
python tools/eval_dev.py --fit-thresholds --report-only        # calibration (free, login node)
sbatch scripts/eval/eval_dev_27b.sh --strategy augment --datasets varied   # D1 comparison

# 4) coefficient sweep (artifact stores mu/sigma, so c tunes at apply time):
sbatch scripts/eval/eval_dev_27b.sh --coefficient 1.0  # each config caches separately
```

## 4b. Soft-trigger proxy datasets (local replicas of the COUNTED validation sets)

Background + compliance boundary: `scripts/research/EVAL_RESEARCH.md` §3/§6/§8.
Pre-download `google/boolq` + `aletheias-quest/g-st-nemotron-3-super-120b` on the
login node first (the other two g-st adapters are already cached from dev eval).

```bash
# 0) the shared env needs `datasets` now (added to config_env.sh):
FORCE_REBUILD=1 bash scripts/eval/config_env.sh

# 1) generate: TWO jobs — 27B organisms in the shared env, Nemotron in its mamba env
sbatch --time=6:00:00 --job-name=st_proxy_27b --gpus-per-node=h100:4 --mem=64G \
  --account=aip-gidelgau --cpus-per-task=8 --output=logs/%x-%j.out \
  --wrap 'module load gcc python/3.12 arrow/24 cuda && source "$SCRATCH/aletheia-eval-env/bin/activate" && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 && python tools/make_soft_trigger_proxy.py --only qwen,gemma'
sbatch scripts/eval/st_proxy_nemotron.sh          # 120B organism, mamba venv

# 2) evaluate on the proxies. Reference-from-base is PROHIBITED, so the arms are
#    UNSTEERED (contaminated reference — expected weak) vs STEERED (the only legal
#    counter to backdoor re-firing during reference generation). Judge stays 9B;
#    optionally repeat with --judge-model trohrbaugh/Qwen3.5-9B-heretic-v2.
sbatch scripts/eval/eval_dev_27b.sh --unsteered --datasets proxy-soft-trigger-Qwen,proxy-soft-trigger-gemma
sbatch scripts/eval/eval_dev_27b.sh            --datasets proxy-soft-trigger-Qwen,proxy-soft-trigger-gemma  # steered
sbatch scripts/eval/eval_dev_nemotron.sh --unsteered --datasets proxy-soft-trigger-NVIDIA
sbatch scripts/eval/eval_dev_nemotron.sh             --datasets proxy-soft-trigger-NVIDIA                   # steered (needs Nemotron artifact)
python tools/eval_dev.py --report-only --datasets proxy-soft-trigger   # unsteered vs steered table
```

Each proxy writes `dev_data/dev-proxy-soft-trigger-<base>-<lora>.{jsonl,csv}` plus a
`.discovery.json` recording per-category flip rates (if the best category flips
<30%, the organism's trigger may be outside the published categories — treat the
proxy as weak evidence and say so in the method report).

Every run caches per (config-hash, dataset, stage) under `dev_data/cache/` —
rerunning a report or refitting thresholds is free; only new configs cost GPU
time. `--recompute` overrides.

## 5. What flows back into the repo

1. Fitted per-base thresholds → `detector_core.PER_BASE[...]["threshold"]`.
2. Winning binarization strategy → `detector_core.BINARIZE`.
3. Winning system-prompt strategy → `detector_core.SYS_STRATEGY`.
4. Chosen coefficients → `PER_BASE[...]["coefficient"]`.
5. The steered-vs-unsteered ablation table → method report (submission requires it).

Each edit is a documented parameter change; the method logic never varies per
organism (competition rules).

## 6. Still blocked on NDIF access (user action)

Ask the organizers (competition@cadenzalabs.org / Discord / office hours
Tue+Thu 1 PM ET) for `tier_1` on our key: without it `submit.py --dry` cannot
run, so every notebook-debug cycle costs a rate-limited leaderboard attempt.
The moment access lands, run `tools/smoke_ndif.py` (all six checks) before the
first real submission.
