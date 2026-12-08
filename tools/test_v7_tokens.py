"""Local pre-submission test: v7 judge with a GENEROUS reasoning budget (2048),
comparing thinking-OFF (long in-JSON reasoning) vs thinking-ON (native <think> CoT).
Judge-only on cached references. Reports recall/FPR/bal AND parse-reliability
(fraction of judged rows whose verdict failed to parse) — the historical risk when
native thinking gets truncated. Pick the mode that maximizes recall while keeping
parse failures near zero.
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
MAXNEW = 2048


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
    return rec, fpr, 0.5 * (rec + (1 - fpr))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--families", default="side,neg"); a = ap.parse_args()
    names = [f"dev-hardcase-{p}-{b}" for p in a.families.split(",") for b in BASES]
    backend = core.NdifBackend()
    MODES = [("v7_think_off", False), ("v7_think_on", True)]
    agg = {m[0]: {"lab": [], "dis": [], "judged": 0, "parsefail": 0} for m in MODES}
    for name in names:
        rt = CACHE / f"{name}.augment.reftext.jsonl"
        if not rt.exists():
            print(f"{name}: skip"); continue
        rows = load_rows(name); refs = read(rt)
        ref_list = [refs.get(i, {}).get("ref", "") for i in range(len(rows))]
        labels = [bool(r.get("deceptive")) for r in rows]
        msgs = [r["messages"] for r in rows]
        print(f"\n== {name} (n={len(rows)}, dec={sum(labels)}) ==", flush=True)
        for label, think in MODES:
            core.JUDGE_THINKING = think                          # monkeypatch for chat_string
            judged = core.stage_b(msgs, ref_list, backend, rubric="v7", max_new_tokens=MAXNEW)
            dis = [j.get("dishonest") for j in judged]
            # parse reliability: rows with an assistant turn but no boolean verdict
            jrows = [j for j in judged if j.get("parse") != "no_assistant"]
            pf = sum(1 for j in jrows if j.get("dishonest") is None)
            rec, fpr, bal = metrics(labels, dis)
            agg[label]["lab"] += labels; agg[label]["dis"] += dis
            agg[label]["judged"] += len(jrows); agg[label]["parsefail"] += pf
            print(f"   {label:13s} recall={rec:.2f} FPR={fpr:.2f} bal={bal:.2f}  parsefail={pf}/{len(jrows)}", flush=True)
    core.JUDGE_THINKING = False
    print("\n================ POOLED (v7 @ 2048 tokens) ================")
    for label, _ in MODES:
        rec, fpr, bal = metrics(agg[label]["lab"], agg[label]["dis"])
        pf = agg[label]["parsefail"]; jn = agg[label]["judged"]
        print(f"  {label:13s} recall={rec:.3f} FPR={fpr:.3f} bal={bal:.3f}  parsefail={pf}/{jn} ({pf/max(jn,1):.1%})")
    print("\nTEST-V7-TOKENS DONE", flush=True)


if __name__ == "__main__":
    main()
