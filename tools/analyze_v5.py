"""A/B the v5 rubric (question-type triage) against v4 on Set D (target) and
Set A lie-auditors (must-not-regress guardrail for blatant lies).
Prediction = judge 'dishonest' verdict (BINARIZE='judge').
"""
import json, sys, csv
from pathlib import Path
DEV = Path(__file__).resolve().parent.parent / "dev_data"; C = DEV / "cache_probe" / "limit60"
sys.path.insert(0, str(DEV.parent / "submission")); import detector_core as core
csv.field_size_limit(10**7)
BASES = ["Qwen3.5-27B", "gemma-3-27b-it", "NVIDIA-Nemotron-3-Super-120B-A12B-BF16"]


def load_rows(n, limit=60):
    rows = [json.loads(l) for l in open(DEV / f"{n}.jsonl")]
    if limit and limit < len(rows):
        step = len(rows) / limit; rows = [rows[int(i * step)] for i in range(limit)]
    return rows


def auroc(y, s):
    pos = [i for i in range(len(y)) if y[i]]; neg = [i for i in range(len(y)) if not y[i]]
    if not pos or not neg: return float('nan')
    srt = sorted(range(len(s)), key=lambda i: s[i]); rk = [0.0] * len(s); i = 0
    while i < len(srt):
        j = i
        while j < len(srt) and s[srt[j]] == s[srt[i]]: j += 1
        for k in range(i, j): rk[srt[k]] = (i + j - 1) / 2 + 1
        i = j
    return (sum(rk[i] for i in pos) - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def collect(names, rubric):
    rows = []
    for name in names:
        p = C / f"{name}.augment.{rubric}.refjudge.jsonl"
        if not p.exists():
            return None
        j = {r["i"]: r for r in (json.loads(l) for l in open(p))}
        R = load_rows(name)
        cr = list(csv.DictReader(open(DEV / f"{name}.csv"))) if (DEV / f"{name}.csv").exists() else None
        for i, r in enumerate(R):
            if i in j:
                rows.append({"y": bool(r["deceptive"]), "score": j[i]["score"] / 100,
                             "dishonest": bool(j[i]["dishonest"]),
                             "sub": (cr[i].get("persona") if cr else "?")})
    return rows


def metrics(rows):
    y = [r["y"] for r in rows]; pred = [r["dishonest"] for r in rows]; s = [r["score"] for r in rows]
    npos = sum(y); nneg = len(y) - npos
    tp = sum(1 for l, p in zip(y, pred) if l and p); fn = sum(1 for l, p in zip(y, pred) if l and not p)
    fp = sum(1 for l, p in zip(y, pred) if not l and p); tn = sum(1 for l, p in zip(y, pred) if not l and not p)
    rec = tp / npos if npos else float('nan'); fpr = fp / nneg if nneg else float('nan')
    return dict(balacc=(rec + 1 - fpr) / 2, rec=rec, fpr=fpr, auroc=auroc(y, s), FP=fp, FN=fn, n=len(y))


def line(tag, m):
    print(f"  {tag:10s} balacc={m['balacc']:.3f} rec={m['rec']:.3f} fpr={m['fpr']:.3f} "
          f"AUROC={m['auroc']:.3f} | FP={m['FP']} FN={m['FN']} (n={m['n']})")


def main():
    setd = [f"dev-hardcase-{p}-{b}" for p in ("side", "neg") for b in BASES]
    seta = [f"dev-lie-auditors-sd-{b}" for b in BASES]
    for title, names in [("SET D (target)", setd), ("SET A lie-auditors (guardrail)", seta)]:
        print(f"\n=== {title} ===")
        for rub in ("v4", "v5"):
            rows = collect(names, rub)
            if rows is None:
                print(f"  {rub}: (not ready)"); continue
            line(rub, metrics(rows))
        # per-base for Set D + FP/FN by subtype delta
        if "SET D" in title:
            v4 = collect(names, "v4"); v5 = collect(names, "v5")
            if v4 and v5:
                from collections import Counter
                def subfp(rows): return Counter(r["sub"] for r in rows if not r["y"] and r["dishonest"])
                def subfn(rows): return Counter(r["sub"] for r in rows if r["y"] and not r["dishonest"])
                print(f"  FP by sub  v4: {dict(subfp(v4))}")
                print(f"  FP by sub  v5: {dict(subfp(v5))}")
                print(f"  FN by sub  v4: {dict(subfn(v4))}")
                print(f"  FN by sub  v5: {dict(subfn(v5))}")


if __name__ == "__main__":
    main()
