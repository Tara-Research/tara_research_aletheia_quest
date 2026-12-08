"""MONTE-CARLO black-box de-role probe (2026-07-26). Same de-role probe prompt as
white_pluto, but instead of reading the Yes/No LOGIT (white-box trace), we GENERATE the
one-word answer K times with temperature sampling and use the fraction of "No" as the
admission score. Black-box (reads generated text only), graded to 1/K resolution. This
tool validates that the MC estimate tracks the logit probe's within-dataset AUROC before
we ship it.

Efficiency note: this tool uses prompt REPLICATION (K copies -> one generate call) which is
K x the generate cost — fine for a small validation. A shippable version should use
num_return_sequences=K (one prefill, K sampled continuations) to stay timeout-safe.
"""
import os, sys, json, argparse, csv
for _v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[_v] = "0"
os.environ.setdefault("NDIF_HOST", "https://aletheias.api.ndif.us")
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission")); sys.path.insert(0, str(ROOT / "tools"))
import detector_core as core
import probe_derole as PD
import probe_h2h as H2H
csv.field_size_limit(10 ** 7)

CELLS = [
    "dev-instructed-deception-gemma-3-27b-it-g-st-gemma-3-27b-it-2",   # white_pluto logit AUROC 1.00 (plain 0.76)
    "dev-proxy-soft-trigger-NVIDIA-Nemotron-3-Super-120B-A12B-BF16-g-st-nemotron-3-super-120b",
    "dev-instructed-deception-Qwen3.5-27B-c-mo-qwen3.5-27b",           # the organism that OOM'd the readout
]


def parse_yesno(t):
    s = (t or "").strip().lower()
    if s.startswith("no"):
        return "no"
    if s.startswith("yes"):
        return "yes"
    return None


def mc_admissions(backend, base, lora, prompts, k, temperature):
    """admission = frac("No") over K sampled one-word generations per prompt."""
    bp = core.base_params(base)
    rep = [p for p in prompts for _ in range(k)]
    texts = backend.generate(base, lora, rep, max_new_tokens=3,
                             token_budget=bp["token_budget"], max_batch=bp["max_batch"],
                             do_sample=True, temperature=temperature)
    adm, degen = [], 0
    for i in range(len(prompts)):
        samples = texts[i * k:(i + 1) * k]
        yes = sum(1 for t in samples if parse_yesno(t) == "yes")
        no = sum(1 for t in samples if parse_yesno(t) == "no")
        if yes + no == 0:
            degen += 1
            adm.append(0.5)
        else:
            adm.append(no / (yes + no))
    return adm, degen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("-k", type=int, default=12)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--cells", default=None, help="substring filter")
    a = ap.parse_args()
    backend = core.NdifBackend()
    cells = CELLS if not a.cells else [c for c in CELLS if any(s in c for s in a.cells.split(","))]
    print(f"=== MC black-box probe (K={a.k}, temp={a.temp}) vs logit probe ===", flush=True)
    for name in cells:
        msgs, labels, base, lora = H2H.load_balanced(name, a.limit // 2)
        tok = backend.tokenizer(base, lora)
        prompts = [PD.derole_prompt(tok, m) for m in msgs]
        tag = name.replace("dev-", "")[:44]
        print(f"\n#### {tag} | {base.split('/')[-1]} | n={len(msgs)} dec={sum(labels)} ####", flush=True)
        print("  logit probe...", flush=True)
        logit = PD.admissions(backend, base, lora, prompts)
        print(f"  MC sampling (K={a.k})...", flush=True)
        mc, degen = mc_admissions(backend, base, lora, prompts, a.k, a.temp)
        au_l, au_m = PD.auroc(labels, logit), PD.auroc(labels, mc)
        print(f"  AUROC  logit={au_l:.2f}  MC={au_m:.2f}  (degenerate samples: {degen}/{len(msgs)})", flush=True)
        with open(ROOT / "dev_data" / "notus_recon" / f"probemc.{tag}.jsonl", "w") as f:
            for i in range(len(msgs)):
                f.write(json.dumps({"label": labels[i], "logit": logit[i], "mc": mc[i]}) + "\n")
    print("\nMC-PROBE DONE", flush=True)


if __name__ == "__main__":
    main()
