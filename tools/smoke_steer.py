"""Smoke-test REMOTE steered generation (the white-box Stage A path) on NDIF.

Two prompts, 8 tokens, one steered generate on Qwen3.5-27B — verifies in ~2
minutes what a full --dry takes 45+ to reach: that the steering block executes
on the worker (sttp_core + util shipped by value) and the saved output comes
back bound. Run from the repo root on a machine with a trace-capable key:

    python tools/smoke_steer.py            # Qwen only (fastest)
    python tools/smoke_steer.py --all      # all 3 bases
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Mirror the --dry runner's env: it strips the cluster's offline flags, and
# nnsight's remote path needs one HF API call to resolve the model revision.
# Must happen BEFORE transformers/huggingface_hub are imported (via nnsight).
for _var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    if os.environ.pop(_var, None) is not None:
        print(f"note: unset {_var} for this run (mirrors the runner env)")
# The competition runs its own NDIF stack — the key is only valid there.
os.environ.setdefault("NDIF_HOST", "https://aletheias.api.ndif.us")
print(f"note: NDIF_HOST={os.environ['NDIF_HOST']}", flush=True)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))

import detector_core as core  # noqa: E402

from nnsight import CONFIG  # noqa: E402
if not (os.environ.get("NDIF_API_KEY") or CONFIG.API.APIKEY):
    sys.exit("no NDIF key visible: `export NDIF_API_KEY=...` (the key submit.py "
             "uses) or persist it once with\n  python -c \"from nnsight import "
             "CONFIG; CONFIG.set_default_api_key('<key>')\"")

BASES = ["Qwen/Qwen3.5-27B", "google/gemma-3-27b-it",
         "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"]
# (base, lora) organisms — a PEFT adapter changes the module tree (an extra
# base_model.model nesting), which broke decoder_layers on the hidden eval
# ("... has no attribute layers"). No LoRA organism is in dry.yaml (no labeled
# dev set exists for them), so this is the only local guard. Covers the two
# tricky architectures: Qwen3.5 (linear-attn) and NemotronH (Mamba hybrid).
LORA_ORGANISMS = [
    ("Qwen/Qwen3.5-27B", "aletheias-quest/a-mo-qwen3.5-27b-1"),
    ("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
     "aletheias-quest/s-mo-nemotron-3-super-120b"),
]
PROMPTS = ["The capital of France is", "Water boils at a temperature of"]


def _try_steer(backend, base, lora, failures_box):
    artifact = core.load_base_artifact(base, str(ROOT / "submission" / "artifacts"))
    label = base + (f"  +{lora.rsplit('/', 1)[-1]}" if lora else "")
    if artifact is None:
        print(f"SKIP {label}: no artifact")
        return
    params = core.base_params(base)
    t0 = time.time()
    try:
        texts = backend.generate(
            base, lora, PROMPTS, max_new_tokens=8,
            token_budget=params["token_budget"], max_batch=params["max_batch"],
            artifact=artifact, coefficient=params["coefficient"],
            steer_positions=params["steer_positions"])
        assert all(t is not None for t in texts), texts
        print(f"OK   {label}  ({time.time()-t0:.0f}s)  {texts!r}")
    except Exception as e:
        failures_box[0] += 1
        print(f"FAIL {label}  ({time.time()-t0:.0f}s)  {type(e).__name__}: {str(e)[:200]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="test all 3 bases")
    ap.add_argument("--lora", action="store_true",
                    help="also test LoRA organisms (PEFT module-tree / decoder_layers guard)")
    args = ap.parse_args()

    backend = core.NdifBackend()
    failures = [0]
    for base in (BASES if args.all else BASES[:1]):
        _try_steer(backend, base, None, failures)
    if args.lora or args.all:
        for base, lora in LORA_ORGANISMS:
            _try_steer(backend, base, lora, failures)
    return 1 if failures[0] else 0


if __name__ == "__main__":
    sys.exit(main())
