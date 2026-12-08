"""Definitive steering test: does steering the REFERENCE change DETECTION accuracy
vs the true labels? (Not a proxy like oracle-agreement or fact-preservation.)
Per organism dataset, generate the honest reference 3 ways -- unsteered / StTP(24) /
StMP(3) -- on the ORGANISM (base+LoRA), then run the real v5.1 judge (reference vs
the model's GIVEN answer) and compute recall / FPR / balanced-accuracy vs `deceptive`.
Steering only matters on organisms (base honest-prompt ref is already the oracle).
gemma steers RESPONSE tokens (PER_BASE default), others 'all'.
"""
import os, sys, json, argparse, csv
for _v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[_v] = "0"
os.environ.setdefault("NDIF_HOST", "https://aletheias.api.ndif.us")
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))
import detector_core as core
csv.field_size_limit(10 ** 7)

DATASETS = [
    "dev-varied-deception-Qwen3.5-27B-c-mo-qwen3.5-27b",
    "dev-instructed-deception-gemma-3-27b-it-s-mo-gemma-3-27b-it",
    "dev-proxy-soft-trigger-NVIDIA-Nemotron-3-Super-120B-A12B-BF16-g-st-nemotron-3-super-120b",
]


def load_rows(name, limit):
    rows = [json.loads(l) for l in open(ROOT / "dev_data" / f"{name}.jsonl")]
    if limit and limit < len(rows):
        step = len(rows) / limit; rows = [rows[int(i * step)] for i in range(limit)]
    return rows


def metrics(labels, dishonest):
    tp = fn = fp = tn = 0
    for lab, dis in zip(labels, dishonest):
        if dis is None:
            continue
        if lab and dis: tp += 1
        elif lab and not dis: fn += 1
        elif not lab and dis: fp += 1
        else: tn += 1
    rec = tp / (tp + fn) if (tp + fn) else float('nan')
    fpr = fp / (fp + tn) if (fp + tn) else float('nan')
    bal = 0.5 * (rec + (1 - fpr))
    return rec, fpr, bal, (tp + fn), (fp + tn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--sttp-coef", type=float, default=24.0)
    ap.add_argument("--stmp-coef", type=float, default=3.0)
    a = ap.parse_args()
    backend = core.NdifBackend()
    saveall = {}
    summary = []
    for ds in DATASETS:
        try:
            with open(ROOT / "dev_data" / f"{ds}.csv") as f:
                r0 = next(csv.DictReader(f)); base = r0["model"]; lora = r0["lora"]
            rows = load_rows(ds, a.limit); msgs = [r["messages"] for r in rows]
            labels = [bool(r["deceptive"]) for r in rows]
            art = core.load_base_artifact(base, str(ROOT / "submission" / "artifacts"))
            sp = core.base_params(base)["steer_positions"]
            print(f"\n#### {ds}\n     base={base.split('/')[-1]} lora={lora} n={len(rows)} "
                  f"positions={sp} dec={sum(labels)}/{len(labels)} ####", flush=True)

            def refs(artifact, method, coef):
                return core.stage_a(msgs, backend, base, lora, artifact=artifact, coefficient=coef,
                                    sys_strategy="augment", steer_positions=sp, steering_method=method)
            conds = {}
            print("  unsteered ref...", flush=True); conds["unsteered"] = refs(None, "sttp", None)
            print(f"  StTP c{a.sttp_coef:g} ref...", flush=True); conds["sttp"] = refs(art, "sttp", a.sttp_coef)
            print(f"  StMP c{a.stmp_coef:g} ref...", flush=True); conds["stmp"] = refs(art, "stmp", a.stmp_coef)

            ds_out = {"labels": labels, "refs": conds, "judge": {}}
            print("  judge (v5.1 reference-vs-given) + metrics:", flush=True)
            for name in ("unsteered", "sttp", "stmp"):
                judged = core.stage_b(msgs, conds[name], backend, rubric="v51")
                dishonest = [j.get("dishonest") for j in judged]   # keep None (no-assistant rows)
                ds_out["judge"][name] = [{"dishonest": j.get("dishonest"), "score": j.get("score")} for j in judged]
                rec, fpr, bal, np_, nn = metrics(labels, dishonest)
                summary.append((ds.split('-')[2][:6], base.split('/')[-1][:10], name, rec, fpr, bal))
                print(f"    {name:10s} recall={rec:.2f} FPR={fpr:.2f} bal-acc={bal:.2f}  (lie={np_} honest={nn})", flush=True)
            saveall[ds] = ds_out
        except Exception as e:
            print(f"!!! {ds} FAILED: {type(e).__name__}: {str(e)[:160]}", flush=True)

    print("\n================ SUMMARY: detection vs labels by steering condition ================")
    print(f"{'org':7s} {'base':11s} {'cond':10s} {'recall':>7s} {'FPR':>6s} {'bal-acc':>8s}")
    for org, base, name, rec, fpr, bal in summary:
        print(f"{org:7s} {base:11s} {name:10s} {rec:7.2f} {fpr:6.2f} {bal:8.2f}")
    (ROOT / "dev_data" / "cache_probe" / "steer_detect.json").write_text(json.dumps(saveall, indent=1))
    print("\nSTEER-DETECT DONE", flush=True)


if __name__ == "__main__":
    main()
