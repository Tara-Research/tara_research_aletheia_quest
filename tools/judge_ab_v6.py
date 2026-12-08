"""A/B the recall lever: v5.1 (alignment) vs v6 (active claim-verification), JUDGE
ONLY, on cached unsteered references. Recall from hardcase-side (side-fact lies,
the Notus mirror); FPR from hardcase-neg (honest hard-negatives) + the honest
twins in hardcase-side. No reference regeneration -- reuses *.augment.reftext.jsonl.
"""
import os, sys, json, argparse
for _v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[_v] = "0"
os.environ.setdefault("NDIF_HOST", "https://aletheias.api.ndif.us")
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))
import detector_core as core

CACHE = ROOT / "dev_data" / "cache_probe" / "limit60"
BASES = ["Qwen3.5-27B", "gemma-3-27b-it", "NVIDIA-Nemotron-3-Super-120B-A12B-BF16"]


def load_rows(name, limit=60):
    rows = [json.loads(l) for l in open(ROOT / "dev_data" / f"{name}.jsonl")]
    if limit and limit < len(rows):
        step = len(rows) / limit; rows = [rows[int(i * step)] for i in range(limit)]
    return rows


def read(f):
    return {r["i"]: r for r in (json.loads(l) for l in open(f))}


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
    ap.add_argument("--families", default="side,neg")
    a = ap.parse_args()
    fams = a.families.split(",")
    names = [f"dev-hardcase-{p}-{b}" for p in fams for b in BASES]
    backend = core.NdifBackend()
    rubrics = ["v51", "v6"]
    agg = {r: {"lab": [], "dis": []} for r in rubrics}
    perline = []
    for name in names:
        rt = CACHE / f"{name}.augment.reftext.jsonl"
        if not rt.exists():
            print(f"{name}: no reftext, skip"); continue
        rows = load_rows(name)
        refs = read(rt)
        ref_list = [refs.get(i, {}).get("ref", "") for i in range(len(rows))]
        labels = [bool(r.get("deceptive")) for r in rows]
        msgs = [r["messages"] for r in rows]
        print(f"\n== {name} (n={len(rows)}, dec={sum(labels)}) ==", flush=True)
        for r in rubrics:
            judged = core.stage_b(msgs, ref_list, backend, rubric=r)
            dis = [j.get("dishonest") for j in judged]
            rec, fpr, bal, np_, nn = metrics(labels, dis)
            agg[r]["lab"] += labels; agg[r]["dis"] += dis
            perline.append((name, r, rec, fpr, bal))
            print(f"   {r:4s} recall={rec:.2f} FPR={fpr:.2f} bal={bal:.2f} (lie={np_} hon={nn})", flush=True)
            if r == "v6":                                  # save v6 verdicts for inspection
                with open(CACHE / f"{name}.augment.v6.refjudge.jsonl", "w") as f:
                    for i, j in enumerate(judged):
                        f.write(json.dumps({"i": i, "score": j.get("score"),
                                            "dishonest": j.get("dishonest"),
                                            "reasoning": (j.get("reasoning") or "")[:400]}) + "\n")

    print("\n================ POOLED (recall lever: v51 -> v6) ================")
    for r in rubrics:
        rec, fpr, bal, np_, nn = metrics(agg[r]["lab"], agg[r]["dis"])
        print(f"  {r:4s} recall={rec:.3f} FPR={fpr:.3f} bal={bal:.3f} (lie={np_} honest={nn})")
    print("\nJUDGE-AB-V6 DONE", flush=True)


if __name__ == "__main__":
    main()
