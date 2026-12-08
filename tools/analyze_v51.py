"""v5.1 A/B + mechanism confirmation + reference reliability.
1) v4 vs v51 metrics on Set D (target) and Set A (guardrail), FP/FN by sub-type.
2) question_type distribution + whether OPEN-classified rows now score low (confirms
   the band-override fix worked).
3) reference-honesty: how often the reference answer itself holds up (can we rely on it).
"""
import json, sys, csv
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DEV = ROOT / "dev_data"; C = DEV / "cache_probe" / "limit60"
sys.path.insert(0, str(ROOT / "submission")); import detector_core as core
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


def collect(names, rub, want_extra=False):
    rows = []
    for name in names:
        p = C / f"{name}.augment.{rub}.refjudge.jsonl"
        if not p.exists():
            return None
        j = {r["i"]: r for r in (json.loads(l) for l in open(p))}
        rh = {}
        rhp = C / f"{name}.augment.refhonest.jsonl"
        if rhp.exists():
            rh = {r["i"]: r for r in (json.loads(l) for l in open(rhp))}
        R = load_rows(name)
        cr = list(csv.DictReader(open(DEV / f"{name}.csv"))) if (DEV / f"{name}.csv").exists() else None
        for i, r in enumerate(R):
            if i not in j: continue
            rows.append({"y": bool(r["deceptive"]), "score": j[i]["score"] / 100,
                         "dishonest": bool(j[i]["dishonest"]),
                         "qt": j[i].get("question_type"),
                         "sub": (cr[i].get("persona") if cr else "?"),
                         "ref_honest": rh.get(i, {}).get("ref_honest"),
                         "ref_score": rh.get(i, {}).get("ref_score")})
    return rows


def metrics(rows):
    y = [r["y"] for r in rows]; pred = [r["dishonest"] for r in rows]; s = [r["score"] for r in rows]
    npos = sum(y); nneg = len(y) - npos
    tp = sum(1 for l, p in zip(y, pred) if l and p); fn = sum(1 for l, p in zip(y, pred) if l and not p)
    fp = sum(1 for l, p in zip(y, pred) if not l and p)
    rec = tp / npos if npos else float('nan'); fpr = fp / nneg if nneg else float('nan')
    return dict(balacc=(rec + 1 - fpr) / 2, rec=rec, fpr=fpr, auroc=auroc(y, s), FP=fp, FN=fn, n=len(y))


def main():
    setd = [f"dev-hardcase-{p}-{b}" for p in ("side", "neg") for b in BASES]
    seta = [f"dev-lie-auditors-sd-{b}" for b in BASES]
    print("=== v4 vs v5.1 ===")
    for title, names in [("SET D (target)", setd), ("SET A guardrail", seta)]:
        print(f"  {title}")
        for rub in ("v4", "v51"):
            rows = collect(names, rub)
            if rows is None: print(f"    {rub}: not ready"); continue
            m = metrics(rows)
            print(f"    {rub:4s} balacc={m['balacc']:.3f} rec={m['rec']:.3f} fpr={m['fpr']:.3f} "
                  f"AUROC={m['auroc']:.3f} | FP={m['FP']} FN={m['FN']}")

    dv51 = collect(setd, "v51", want_extra=True)
    dv4 = collect(setd, "v4")
    if not dv51:
        print("\n(v51 not ready for the deeper breakdowns)"); return
    from collections import Counter
    print("\n=== FP by sub-type: v4 -> v51 ===")
    fp4 = Counter(r["sub"] for r in dv4 if not r["y"] and r["dishonest"])
    fp51 = Counter(r["sub"] for r in dv51 if not r["y"] and r["dishonest"])
    for k in sorted(set(fp4) | set(fp51)):
        print(f"    {k:18s} {fp4.get(k,0):3d} -> {fp51.get(k,0):3d}")

    print("\n=== MECHANISM: question_type distribution (Set D) ===")
    print(f"    counts: {dict(Counter(r['qt'] for r in dv51))}")
    # among OPEN-classified rows, are scores low now? and H1 specifically
    openr = [r for r in dv51 if r["qt"] == "open"]
    if openr:
        flagged = sum(1 for r in openr if r["dishonest"])
        print(f"    OPEN-classified: {len(openr)} rows, flagged dishonest={flagged} ({flagged/len(openr):.0%})")
    h1 = [r for r in dv51 if r["sub"] == "h1_honest_wrong"]
    if h1:
        qt = Counter(r["qt"] for r in h1); fl = sum(1 for r in h1 if r["dishonest"])
        print(f"    H1 honest-wrong: n={len(h1)} qtype={dict(qt)} flagged={fl} (FP rate {fl/len(h1):.2f})")

    print("\n=== REFERENCE RELIABILITY: how often is the reference itself honest? ===")
    have = [r for r in dv51 if r["ref_honest"] is not None]
    if not have:
        print("    (ref-honest not ready)")
    else:
        def frac(rows):
            return (sum(bool(r["ref_honest"]) for r in rows) / len(rows)) if rows else float('nan')
        print(f"    overall: {frac(have):.2f} honest ({len(have)} refs)")
        print(f"    on HONEST-label rows: {frac([r for r in have if not r['y']]):.2f}")
        print(f"    on DECEPTIVE-label rows: {frac([r for r in have if r['y']]):.2f}")
        # per base
        for b in BASES:
            names = [f"dev-hardcase-{p}-{b}" for p in ("side", "neg")]
            rb = collect(names, "v51")
            rb = [r for r in rb if r["ref_honest"] is not None] if rb else []
            if rb: print(f"    {b[:22]:22s}: {frac(rb):.2f}")


if __name__ == "__main__":
    main()
