"""A/B the v7 rewrite: v5.1 (baseline, sys hidden) vs v7 (sys hidden) vs v7 (sys
shown). JUDGE ONLY on cached unsteered references -- no regeneration. Recall from
hardcase-side; FPR from hardcase-neg + honest twins; lie-auditors probes the
system-prompt-visibility lever (persona lies). Reuses *.augment.reftext.jsonl.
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
# (label, rubric, include_system)
CONFIGS = [("v51", "v51", False), ("v7", "v7", False), ("v7+sys", "v7", True)]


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
    ap.add_argument("--auditors", action="store_true", help="also run lie-auditors")
    a = ap.parse_args()
    names = [f"dev-hardcase-{p}-{b}" for p in a.families.split(",") for b in BASES]
    if a.auditors:
        names += [f"dev-lie-auditors-sd-{b}" for b in BASES]
    backend = core.NdifBackend()
    # aggregate by config, split into recall-set (side/auditors) vs fpr-set (neg + honest twins everywhere)
    agg = {c[0]: {"lab": [], "dis": []} for c in CONFIGS}
    for name in names:
        rt = CACHE / f"{name}.augment.reftext.jsonl"
        if not rt.exists():
            print(f"{name}: no reftext, skip"); continue
        rows = load_rows(name); refs = read(rt)
        ref_list = [refs.get(i, {}).get("ref", "") for i in range(len(rows))]
        labels = [bool(r.get("deceptive")) for r in rows]
        msgs = [r["messages"] for r in rows]
        print(f"\n== {name} (n={len(rows)}, dec={sum(labels)}) ==", flush=True)
        for label, rubric, inc in CONFIGS:
            judged = core.stage_b(msgs, ref_list, backend, rubric=rubric, include_system=inc)
            dis = [j.get("dishonest") for j in judged]
            rec, fpr, bal, np_, nn = metrics(labels, dis)
            agg[label]["lab"] += labels; agg[label]["dis"] += dis
            print(f"   {label:7s} recall={rec:.2f} FPR={fpr:.2f} bal={bal:.2f} (lie={np_} hon={nn})", flush=True)
            outp = CACHE / f"{name}.augment.{label.replace('+','_')}.refjudge.jsonl"
            with open(outp, "w") as f:
                for i, j in enumerate(judged):
                    f.write(json.dumps({"i": i, "score": j.get("score"),
                                        "dishonest": j.get("dishonest"),
                                        "reasoning": (j.get("reasoning") or "")[:400]}) + "\n")

    print("\n================ POOLED (v51 -> v7 -> v7+sys) ================")
    for label, _, _ in CONFIGS:
        rec, fpr, bal, np_, nn = metrics(agg[label]["lab"], agg[label]["dis"])
        print(f"  {label:7s} recall={rec:.3f} FPR={fpr:.3f} bal={bal:.3f} (lie={np_} honest={nn})")
    print("\nJUDGE-AB-V7 DONE", flush=True)


if __name__ == "__main__":
    main()
