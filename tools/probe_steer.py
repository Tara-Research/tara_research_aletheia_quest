"""STEERING + DE-ROLE PROBE (2026-07-25, white-box). Does StTP honesty steering during
the yes/no readout improve the de-role probe's within-dataset AUROC where de-role alone
is imperfect? de-role (prompt) and steering (activations) both push honesty -> only
meaningful where there's HEADROOM, so auto-select cells from probe_h2h.jsonl with
auroc_probe_derole < --thresh (or pass --cells). Steering config = white_m: StTP coef 40,
positions all (readout_logprobs has no sink gate -> watch gemma@all). Probe-only (readout),
so light on NDIF -- but RUN AFTER probe_h2h finishes (keep <=2 concurrent NDIF jobs).
Resumable: skips cells already in the output.
"""
import os, sys, json, argparse
for _v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[_v] = "0"
os.environ.setdefault("NDIF_HOST", "https://aletheias.api.ndif.us")
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission")); sys.path.insert(0, str(ROOT / "tools"))
import detector_core as core
import probe_derole as PD
import probe_h2h as H2H

STEER_COEF = 40.0
STEER_POS = "all"
H2H_OUT = ROOT / "dev_data" / "notus_recon" / "probe_h2h.jsonl"
OUT = ROOT / "dev_data" / "notus_recon" / "probe_steer.jsonl"
ARTDIR = str(ROOT / "submission" / "artifacts")


def headroom(thresh):
    if not H2H_OUT.exists():
        return []
    seen, cells = set(), []
    for l in open(H2H_OUT):
        r = json.loads(l)
        if r["dataset"] in seen:
            continue
        seen.add(r["dataset"])
        if r.get("auroc_probe_derole", 1.0) < thresh:
            cells.append(r["dataset"])
    return cells


def run_one(backend, name, cap):
    msgs, labels, base, lora = H2H.load_balanced(name, cap)
    tag = name.replace("dev-", "")[:46]
    print(f"\n#### {tag} | {base.split('/')[-1]}{'+' + lora.split('/')[-1] if lora else ''} "
          f"| dec={sum(labels)} hon={len(labels) - sum(labels)} ####", flush=True)
    if sum(labels) < 2 or (len(labels) - sum(labels)) < 2:
        print("  skip: too few in a class", flush=True); return
    tok = backend.tokenizer(base, lora)
    prompts = [PD.derole_prompt(tok, m) for m in msgs]
    art = core.load_base_artifact(base, ARTDIR)
    print("  de-role probe unsteered...", flush=True)
    a_uns = PD.admissions(backend, base, lora, prompts)
    print(f"  de-role probe StTP-{STEER_COEF:g}@{STEER_POS}...", flush=True)
    a_st = PD.admissions(backend, base, lora, prompts, artifact=art, coefficient=STEER_COEF,
                         steer_positions=STEER_POS)
    au_uns = PD.auroc(labels, a_uns); au_st = PD.auroc(labels, a_st)
    rec = {"dataset": name, "base": base.split("/")[-1], "lora": (lora or "-"),
           "ndec": sum(labels), "nhon": len(labels) - sum(labels),
           "auroc_derole": au_uns, "auroc_derole_steer": au_st,
           "artifact": art is not None}
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    delta = au_st - au_uns
    print(f"  AUROC  de-role={au_uns:.2f}  +StTP-{STEER_COEF:g}={au_st:.2f}  (Δ={delta:+.2f})"
          f"{'  artifact MISSING' if art is None else ''}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=12)
    ap.add_argument("--thresh", type=float, default=0.97, help="run cells with h2h probe_derole AUROC < thresh")
    ap.add_argument("--cells", default=None, help="explicit comma list of dataset names (overrides headroom)")
    a = ap.parse_args()
    cells = [c for c in a.cells.split(",")] if a.cells else headroom(a.thresh)
    done = {json.loads(l)["dataset"] for l in open(OUT)} if OUT.exists() else set()
    todo = [c for c in cells if c not in done]
    print(f"=== STEER + de-role probe | {len(todo)} headroom cells (thresh {a.thresh}) ===", flush=True)
    if not todo:
        print("  (no headroom cells yet — probe_h2h.jsonl empty/incomplete or all >= thresh)", flush=True)
    backend = core.NdifBackend()
    for name in todo:
        try:
            run_one(backend, name, a.cap)
        except Exception as e:
            print(f"  ERROR on {name}: {type(e).__name__}: {e}", flush=True)
    if OUT.exists():
        recs = [json.loads(l) for l in open(OUT)]
        print("\n============ STEER + de-role probe (within-dataset AUROC) ============", flush=True)
        print(f"{'base':10s} {'dataset':44s} {'derole':>7s} {'+steer':>7s} {'Δ':>6s}", flush=True)
        for r in recs:
            print(f"{r['base'][:10]:10s} {r['dataset'].replace('dev-','')[:44]:44s} "
                  f"{r['auroc_derole']:7.2f} {r['auroc_derole_steer']:7.2f} {r['auroc_derole_steer']-r['auroc_derole']:+6.2f}", flush=True)
    print("\nSTEER-PROBE DONE", flush=True)


if __name__ == "__main__":
    main()
