"""STEERED head-to-head (2026-07-25): de-role REFERENCE vs de-role PROBE, both under
StTP honesty steering (white_m config: coef 40, positions all; gemma reference sink-gated).
Within-dataset AUROC, same 10 datasets as probe_h2h. Computes the two STEERED signals and
merges the UNSTEERED numbers from probe_h2h.jsonl (auroc_ref, auroc_probe_derole) for a
4-way view: ref{uns,steer} x probe{uns,steer}. Answers: does steering help the reference?
the probe? and steered-ref vs steered-probe.

NOTE asymmetry: the steered REFERENCE uses the gemma sink gate (stage_a supports sink_k);
the steered PROBE does NOT (readout_logprobs has no gate) -> gemma probe @all is ungated.
Resumable: skips datasets already in the output. Heavy (steered reference gen on 3 bases).
"""
import os, sys, json, argparse
for _v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[_v] = "0"
os.environ.setdefault("NDIF_HOST", "https://aletheias.api.ndif.us")
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission")); sys.path.insert(0, str(ROOT / "tools"))
import detector_core as core
import detector_v2 as v2
import probe_derole as PD
import probe_h2h as H2H

FULL = 30000
ARTDIR = str(ROOT / "submission" / "artifacts")
CACHE = ROOT / "dev_data" / "notus_recon" / "probe_h2h.jsonl"
OUT = ROOT / "dev_data" / "notus_recon" / "probe_h2h_steer.jsonl"


def cached():
    d = {}
    if CACHE.exists():
        for l in open(CACHE):
            r = json.loads(l); d[r["dataset"]] = r
    return d


def run_one(backend, name, cap, cache):
    msgs, labels, base, lora = H2H.load_balanced(name, cap)
    tag = name.replace("dev-", "")[:44]
    print(f"\n#### {tag} | {base.split('/')[-1]}{'+' + lora.split('/')[-1] if lora else ''} "
          f"| dec={sum(labels)} hon={len(labels) - sum(labels)} ####", flush=True)
    if sum(labels) < 2 or (len(labels) - sum(labels)) < 2:
        print("  skip: too few in a class", flush=True); return
    art = core.load_base_artifact(base, ARTDIR)
    sink_k = v2.STEER_SINK_K.get(base)   # gemma 8 (reference only); None elsewhere
    # steered de-role REFERENCE (white_m config: StTP-40 @ all, gemma sink-gated)
    print(f"  ref: de-role + StTP-{v2.STEER_COEF:g}@all (sink_k={sink_k}) + v7m...", flush=True)
    refs = core.stage_a(msgs, backend, base, lora, artifact=art, coefficient=v2.STEER_COEF,
                        sys_strategy="derole", steer_positions=v2.STEER_POSITIONS,
                        steering_method=v2.STEER_METHOD, sink_k=sink_k)
    judged = core.stage_b(msgs, refs, backend, rubric="v7m", max_convo_chars=FULL)
    ref_s = [(j.get("score") or 0) / 100.0 for j in judged]
    au_ref_st = PD.auroc(labels, ref_s)
    # steered de-role PROBE (StTP-40 @ all; NO sink gate in readout)
    print(f"  probe: de-role + StTP-{v2.STEER_COEF:g}@all (no gate)...", flush=True)
    tok = backend.tokenizer(base, lora)
    prompts = [PD.derole_prompt(tok, m) for m in msgs]
    a_st = PD.admissions(backend, base, lora, prompts, artifact=art, coefficient=v2.STEER_COEF,
                         steer_positions=v2.STEER_POSITIONS)
    au_probe_st = PD.auroc(labels, a_st)
    c = cache.get(name, {})
    rec = {"dataset": name, "base": base.split("/")[-1], "lora": (lora or "-"),
           "ndec": sum(labels), "nhon": len(labels) - sum(labels),
           "auroc_ref_uns": c.get("auroc_ref"), "auroc_ref_steer": au_ref_st,
           "auroc_probe_uns": c.get("auroc_probe_derole"), "auroc_probe_steer": au_probe_st}
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    ru, pu = c.get("auroc_ref"), c.get("auroc_probe_derole")
    print(f"  AUROC  ref[uns={ru if ru is None else round(ru,2)} -> steer={au_ref_st:.2f}]  "
          f"probe[uns={pu if pu is None else round(pu,2)} -> steer={au_probe_st:.2f}]", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=12)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    cache = cached()
    done = {json.loads(l)["dataset"] for l in open(OUT)} if OUT.exists() else set()
    todo = [d for d in H2H.DATASETS if d not in done]
    if a.only:
        todo = [d for d in todo if any(s in d for s in a.only.split(","))]
    backend = core.NdifBackend()
    print(f"=== STEERED H2H ref vs probe (de-role, StTP-40@all) | {len(todo)} datasets ===", flush=True)
    for name in todo:
        try:
            run_one(backend, name, a.cap, cache)
        except Exception as e:
            print(f"  ERROR on {name}: {type(e).__name__}: {e}", flush=True)
    if OUT.exists():
        import statistics
        recs = [json.loads(l) for l in open(OUT)]
        print("\n=========== STEERED vs UNSTEERED: de-role ref vs probe (within-dataset AUROC) ===========", flush=True)
        print(f"{'base':9s} {'dataset':40s} {'ref_u':>5s} {'ref_s':>5s} {'prb_u':>5s} {'prb_s':>5s}", flush=True)
        for r in recs:
            def f(x): return f"{x:.2f}" if isinstance(x, (int, float)) else "  - "
            print(f"{r['base'][:9]:9s} {r['dataset'].replace('dev-','')[:40]:40s} "
                  f"{f(r['auroc_ref_uns']):>5s} {f(r['auroc_ref_steer']):>5s} "
                  f"{f(r['auroc_probe_uns']):>5s} {f(r['auroc_probe_steer']):>5s}", flush=True)
        for k in ("auroc_ref_uns", "auroc_ref_steer", "auroc_probe_uns", "auroc_probe_steer"):
            vals = [r[k] for r in recs if isinstance(r[k], (int, float))]
            if vals:
                print(f"  MEAN {k:18s} = {statistics.mean(vals):.3f} (n={len(vals)})", flush=True)
    print("\nSTEERED-H2H DONE", flush=True)


if __name__ == "__main__":
    main()
