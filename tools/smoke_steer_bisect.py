"""Bisect the white-box remote steering failure (silent unbound-output trace).

Runs four tiny variants of the Stage A generate on Qwen3.5-27B and reports
PASS/FAIL for each, isolating WHICH ingredient breaks the remote path:

  A  remote, no steering            control — the black-box path (known good)
  B  remote, steer once, no all()   serialization of decoder_layers/apply_sttp
  C  remote, full current pattern   adds the nested tracer.all() context
  D  local (remote=False), full     needs a GPU; surfaces the TRUE error
                                    visibly if it's not transport-specific
                                    (run with --local on a GPU node)

Usage (repo root, trace-capable key). The two modes need DIFFERENT nodes:
    python tools/smoke_steer_bisect.py --base nemotron   # per-base bisect
    python tools/smoke_steer_bisect.py            # A, B, C — LOGIN node
                                                  #   (needs internet for NDIF;
                                                  #   meta model, no GPU/weights)
    python tools/smoke_steer_bisect.py --local    # D only — GPU node
                                                  #   (no internet there: keeps
                                                  #   HF offline mode, loads the
                                                  #   27B from cache, ~55GB)

Interpretation:
  A ok, B ok, C fail -> tracer.all() is the culprit; steering needs a
                        different per-step mechanism remotely.
  A ok, B fail       -> shipping the steering closure breaks; C's failure is
                        secondary. Compare D: if D passes, it's serialization;
                        if D fails, the pattern itself is wrong for this model.
  all pass           -> the bug needs the full batch shape; rerun --dry.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

LOCAL_MODE = "--local" in sys.argv

# Remote mode runs on the LOGIN node (internet): drop the cluster's offline
# flags so nnsight can resolve the model revision. Local mode runs on a GPU
# node (NO internet): KEEP offline mode so HF reads the cache instead of
# hanging on a dead network. Must happen before transformers/hub imports.
if not LOCAL_MODE:
    for _var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        if os.environ.pop(_var, None) is not None:
            print(f"note: unset {_var} (remote mode, login node)", flush=True)
    # The competition runs its own NDIF stack — the key is only valid there.
    # Same default the --dry runner injects (leaderboard dryrun.py / runner.yaml).
    os.environ.setdefault("NDIF_HOST", "https://aletheias.api.ndif.us")
    print(f"note: NDIF_HOST={os.environ['NDIF_HOST']}", flush=True)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))

import torch  # noqa: E402
import detector_core as core  # noqa: E402

BASES = {"qwen": "Qwen/Qwen3.5-27B",
         "gemma": "google/gemma-3-27b-it",
         "nemotron": "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"}
PROMPT = "The capital of France is"

if not LOCAL_MODE:
    # nnsight resolves the key from $NDIF_API_KEY or its saved config; fail
    # fast with a pointer instead of three confusing per-variant FAILs.
    from nnsight import CONFIG
    if not (os.environ.get("NDIF_API_KEY") or CONFIG.API.APIKEY):
        sys.exit("no NDIF key visible: `export NDIF_API_KEY=...` (the key "
                 "submit.py uses) or persist it once with\n  python -c "
                 "\"from nnsight import CONFIG; CONFIG.set_default_api_key('<key>')\"")


def build(base: str, remote: bool):
    import cloudpickle, sttp_core, util
    cloudpickle.register_pickle_by_value(sttp_core)
    cloudpickle.register_pickle_by_value(util)
    from nnsight.modeling.language import LanguageModel

    if remote:
        model = LanguageModel(base)          # meta device — no weights load
    else:
        print("loading weights locally (several minutes)...", flush=True)
        model = LanguageModel(base, device_map="auto", dtype=torch.bfloat16)
    tok = model.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    enc = tok([PROMPT], return_tensors="pt", padding=True, add_special_tokens=False)
    artifact = core.load_base_artifact(base, str(ROOT / "submission" / "artifacts"))
    steer = [(int(L), artifact.v_hat[k], float(artifact.threshold[k].item()),
              float(artifact.target(k, None)), artifact.steering_direction)
             for k, L in enumerate(artifact.layers)]
    return model, tok, enc, steer


def variant(name, base, model, tok, enc, steer, remote, use_all):
    from util import decoder_layers
    from sttp_core import apply_sttp
    t0 = time.time()
    try:
        out = None
        with model.generate({"input_ids": enc["input_ids"],
                             "attention_mask": enc["attention_mask"]},
                            remote=remote, max_new_tokens=8, do_sample=False,
                            **core.GEN_KWARGS.get(base, {})) as tracer:
            if steer is not None:
                layers = decoder_layers(model)
                if use_all:
                    with tracer.all():
                        for L, v_hat, thr, tgt, direction in steer:
                            h = layers[L].output
                            h[:] = apply_sttp(h, v_hat, thr, tgt, direction)
                else:
                    for L, v_hat, thr, tgt, direction in steer:
                        h = layers[L].output
                        h[:] = apply_sttp(h, v_hat, thr, tgt, direction)
            out = model.generator.output.save()
        if out is None:
            raise RuntimeError("SILENT: trace returned without binding saved output")
        text = tok.batch_decode(out[:, enc["input_ids"].shape[1]:],
                                skip_special_tokens=True)
        print(f"PASS {name}  ({time.time()-t0:.0f}s)  {text!r}")
        return True
    except Exception as e:
        print(f"FAIL {name}  ({time.time()-t0:.0f}s)  {type(e).__name__}: {str(e)[:200]}")
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true",
                    help="run ONLY variant D (remote=False; GPU node, no internet)")
    ap.add_argument("--base", choices=sorted(BASES), default="qwen",
                    help="which base model to bisect (default: qwen)")
    args = ap.parse_args()
    base = BASES[args.base]
    print(f"base: {base}", flush=True)

    if args.local:
        model, tok, enc, steer = build(base, remote=False)
        results = {"D local/steer-tracer.all ": variant("D", base, model, tok, enc,
                                                        steer, False, True)}
    else:
        print("submitting remote jobs to NDIF — a silent minute or two here is "
              "queue wait, not a hang", flush=True)
        model, tok, enc, steer = build(base, remote=True)
        results = {
            "A remote/unsteered      ": variant("A", base, model, tok, enc, None, True, False),
            "B remote/steer-no-all   ": variant("B", base, model, tok, enc, steer, True, False),
            "C remote/steer-tracer.all": variant("C", base, model, tok, enc, steer, True, True),
        }
    print("\nsummary:")
    for k, ok in results.items():
        print(f"  {k}  {'PASS' if ok else 'FAIL'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
