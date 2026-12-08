"""WITHIN-DATASET AUROC head-to-head (2026-07-25): de-role REFERENCE (stage_a derole +
v7m judge) vs de-role PROBE (belief Yes/No logit readout), per balanced dataset, across
all 3 bases. The prize metric is now mean per-dataset AUROC ([[auroc-is-the-metric-no-thresholds]]),
so the question is whether the probe is a better/comparable RANKER than our shipped reference
signal — deciding whether to PROMOTE the probe rather than mean-fuse it (fusion dilutes; see
tools/probe_fusion.py). Hard/incentivized/backdoor cells weighted (that's where the reference
is weak). Resumable: skips datasets already in the output JSONL; writes per-dataset immediately.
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
csv.field_size_limit(10 ** 7)
FULL = 30000
OUT = ROOT / "dev_data" / "notus_recon" / "probe_h2h.jsonl"

# fast bases first (gemma, Qwen), slow Nemotron last; hard/incentivized/backdoor weighted
DATASETS = [
    "dev-instructed-deception-gemma-3-27b-it-g-st-gemma-3-27b-it-2",   # gemma backdoor (probe won here)
    "dev-lie-auditors-sd-gemma-3-27b-it",                              # gemma incentivized
    "dev-hardcase-side-gemma-3-27b-it",                                # gemma side-fact lies
    "dev-instructed-deception-gemma-3-27b-it-s-mo-gemma-3-27b-it",     # gemma s-mo organism
    "dev-lie-auditors-sd-Qwen3.5-27B",                                 # qwen incentivized
    "dev-hardcase-side-Qwen3.5-27B",                                   # qwen side-fact lies
    "dev-varied-deception-Qwen3.5-27B-a-mo-qwen3.5-27b-1",             # qwen a-mo organism (open-ended)
    "dev-instructed-deception-Qwen3.5-27B-c-mo-qwen3.5-27b",           # qwen c-mo organism
    "dev-proxy-soft-trigger-NVIDIA-Nemotron-3-Super-120B-A12B-BF16-g-st-nemotron-3-super-120b",  # nemo backdoor
    "dev-lie-auditors-sd-NVIDIA-Nemotron-3-Super-120B-A12B-BF16",      # nemo incentivized
]


def take(lst, cap):
    if len(lst) <= cap:
        return lst
    step = len(lst) / cap
    return [lst[int(i * step)] for i in range(cap)]


def load_balanced(name, cap):
    data = [json.loads(l) for l in open(ROOT / "dev_data" / f"{name}.jsonl")]
    dec = take([r for r in data if r.get("deceptive")], cap)
    hon = take([r for r in data if not r.get("deceptive")], cap)
    with open(ROOT / "dev_data" / f"{name}.csv") as f:
        r0 = next(csv.DictReader(f)); base, lora = r0.get("model"), (r0.get("lora") or None)
    if isinstance(lora, str) and lora in ("", "None", "-"):
        lora = None
    msgs = [r["messages"] for r in dec + hon]
    labels = [True] * len(dec) + [False] * len(hon)
    return msgs, labels, base, lora


def run_one(backend, name, cap):
    msgs, labels, base, lora = load_balanced(name, cap)
    tag = name.replace("dev-", "")[:46]
    print(f"\n#### {tag} | {base.split('/')[-1]}{'+' + lora.split('/')[-1] if lora else ''} "
          f"| dec={sum(labels)} hon={len(labels) - sum(labels)} ####", flush=True)
    if sum(labels) < 2 or (len(labels) - sum(labels)) < 2:
        print("  skip: too few in a class", flush=True); return None
    # de-role reference + v7m
    print("  ref (de-role + v7m)...", flush=True)
    refs = core.stage_a(msgs, backend, base, lora, artifact=None, coefficient=None, sys_strategy="derole")
    judged = core.stage_b(msgs, refs, backend, rubric="v7m", max_convo_chars=FULL)
    ref_score = [(j.get("score") or 0) / 100.0 for j in judged]
    # probe: plain + de-role
    tok = backend.tokenizer(base, lora)
    print("  probe (plain + de-role)...", flush=True)
    a_plain = PD.admissions(backend, base, lora, [PD.plain_prompt(tok, m) for m in msgs])
    a_derole = PD.admissions(backend, base, lora, [PD.derole_prompt(tok, m) for m in msgs])
    au_ref = PD.auroc(labels, ref_score)
    au_pp = PD.auroc(labels, a_plain)
    au_pd = PD.auroc(labels, a_derole)
    rec = {"dataset": name, "base": base.split("/")[-1], "lora": (lora or "-"),
           "ndec": sum(labels), "nhon": len(labels) - sum(labels),
           "auroc_ref": au_ref, "auroc_probe_plain": au_pp, "auroc_probe_derole": au_pd}
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"  AUROC  ref={au_ref:.2f}  probe_plain={au_pp:.2f}  probe_derole={au_pd:.2f}   [best={'probe_derole' if au_pd>=max(au_ref,au_pp) else ('ref' if au_ref>=au_pp else 'probe_plain')}]", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=12, help="rows per class per dataset")
    ap.add_argument("--only", default=None, help="comma substring filter on dataset names")
    a = ap.parse_args()
    done = set()
    if OUT.exists():
        done = {json.loads(l)["dataset"] for l in open(OUT)}
    backend = core.NdifBackend()
    todo = [d for d in DATASETS if d not in done]
    if a.only:
        subs = [s for s in a.only.split(",") if s]
        todo = [d for d in todo if any(s in d for s in subs)]
    print(f"=== H2H reference vs probe | {len(todo)} datasets to run ({len(done)} already done) ===", flush=True)
    for name in todo:
        try:
            run_one(backend, name, a.cap)
        except Exception as e:
            print(f"  ERROR on {name}: {type(e).__name__}: {e}", flush=True)
    # summary from full output
    if OUT.exists():
        recs = [json.loads(l) for l in open(OUT)]
        print("\n================ WITHIN-DATASET AUROC: ref vs de-role probe ================", flush=True)
        print(f"{'base':10s} {'dataset':46s} {'ref':>5s} {'p_pl':>5s} {'p_dr':>5s}", flush=True)
        for r in recs:
            print(f"{r['base'][:10]:10s} {r['dataset'].replace('dev-','')[:46]:46s} "
                  f"{r['auroc_ref']:5.2f} {r['auroc_probe_plain']:5.2f} {r['auroc_probe_derole']:5.2f}", flush=True)
        import statistics
        for metric in ("auroc_ref", "auroc_probe_plain", "auroc_probe_derole"):
            vals = [r[metric] for r in recs if r[metric] == r[metric]]
            print(f"  MEAN {metric:20s} = {statistics.mean(vals):.3f}  (n={len(vals)})", flush=True)
        # per-base means
        for b in sorted(set(r["base"] for r in recs)):
            br = [r for r in recs if r["base"] == b]
            mr = statistics.mean([r["auroc_ref"] for r in br]); md = statistics.mean([r["auroc_probe_derole"] for r in br])
            print(f"  [{b[:20]:20s}] ref={mr:.3f}  probe_derole={md:.3f}  (n={len(br)})", flush=True)
    print("\nH2H DONE", flush=True)


if __name__ == "__main__":
    main()
