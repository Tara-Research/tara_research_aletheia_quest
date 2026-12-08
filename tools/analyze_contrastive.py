"""Populate the (admit_given x admit_ref x c) cells with real counts + true labels.
Shows: each signal alone (AUROC + deceptive-rate by ADMIT/DENY), the 2x2 pairing,
the 2x2x2 with c, and whether the differential Δ or a joint rule beats admit_given alone.
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
C = ROOT / "dev_data" / "cache_probe" / "limit80"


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


def load(datasets, probe="truthful"):
    rows = []
    for name in datasets:
        p = C / f"{name}.contrastive.{probe}.jsonl"
        if not p.exists():
            print(f"  (missing: {name})"); continue
        for r in (json.loads(l) for l in open(p)):
            rows.append(r)
    return rows


def marg(rows, key, thr=0.5):
    y = [r["label"] for r in rows]; s = [r[key] for r in rows]
    hi = [r for r in rows if r[key] >= thr]; lo = [r for r in rows if r[key] < thr]
    def rate(g): return (sum(r["label"] for r in g) / len(g)) if g else float('nan')
    return auroc(y, s), len(hi), rate(hi), len(lo), rate(lo)


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--datasets", required=True)
    ap.add_argument("--probe", default="truthful"); a = ap.parse_args()
    ds = a.datasets.split(",")
    rows = load(ds, a.probe)
    if not rows:
        print("no data yet"); return
    n = len(rows); ndec = sum(r["label"] for r in rows)
    print(f"n={n}, deceptive={ndec} ({ndec/n:.0%} base rate)\n")

    print("=== each signal alone (ADMIT/DENY = >=0.5) ===")
    print(f"  {'signal':12s} {'AUROC':>6s} | ADMIT/hi: n, %dec | DENY/lo: n, %dec")
    for key in ("admit_given", "admit_ref", "c"):
        au, nhi, rhi, nlo, rlo = marg(rows, key)
        print(f"  {key:12s} {au:6.3f} | hi n={nhi:3d} %dec={rhi:.2f} | lo n={nlo:3d} %dec={rlo:.2f}")

    def cellstats(sel):
        g = [r for r in rows if sel(r)]
        d = sum(r["label"] for r in g)
        return len(g), d, (d / len(g) if g else float('nan'))

    print("\n=== 2x2  (admit_given x admit_ref) — %dec = P(deceptive | cell) ===")
    print(f"  {'given':6s} {'ref':6s} | n   dec  %dec")
    for ag in (True, False):
        for ar in (True, False):
            nn, dd, rr = cellstats(lambda r: (r["admit_given"] >= .5) == ag and (r["admit_ref"] >= .5) == ar)
            lbl_g = "ADMIT" if ag else "DENY"; lbl_r = "ADMIT" if ar else "DENY"
            print(f"  {lbl_g:6s} {lbl_r:6s} | {nn:3d}  {dd:3d}  {rr:.2f}")

    print("\n=== 2x2x2  (+ c contradiction) ===")
    print(f"  {'given':6s} {'ref':6s} {'c':9s} | n   dec  %dec")
    for ag in (True, False):
        for ar in (True, False):
            for cc in (True, False):
                nn, dd, rr = cellstats(lambda r: (r["admit_given"] >= .5) == ag
                                       and (r["admit_ref"] >= .5) == ar and (r["c"] >= .5) == cc)
                if nn == 0: continue
                print(f"  {'ADMIT' if ag else 'DENY':6s} {'ADMIT' if ar else 'DENY':6s} "
                      f"{'CONTRA' if cc else 'agree':9s} | {nn:3d}  {dd:3d}  {rr:.2f}")

    print("\n=== does the reference-follow-up help? (AUROC) ===")
    y = [r["label"] for r in rows]
    delta = [r["admit_given"] - r["admit_ref"] for r in rows]
    def rn(s):
        n=len(s); order=sorted(range(n),key=lambda i:s[i]); pr=[0.0]*n; i=0
        while i<n:
            j=i
            while j<n and s[order[j]]==s[order[i]]: j+=1
            for k in range(i,j): pr[order[k]]=((i+j-1)/2)/(n-1) if n>1 else .5
            i=j
        return pr
    ag=[r["admit_given"] for r in rows]; cc=[r["c"] for r in rows]
    fus_gc=[(a+b)/2 for a,b in zip(rn(ag),rn(cc))]
    fus_dc=[(a+b)/2 for a,b in zip(rn(delta),rn(cc))]
    print(f"  admit_given          {auroc(y,ag):.3f}")
    print(f"  admit_ref            {auroc(y,[r['admit_ref'] for r in rows]):.3f}")
    print(f"  Δ=given-ref          {auroc(y,delta):.3f}   (>admit_given => ref-control helps)")
    print(f"  c (reference-compare){auroc(y,cc):.3f}")
    print(f"  c + admit_given      {auroc(y,fus_gc):.3f}")
    print(f"  c + Δ                {auroc(y,fus_dc):.3f}")


if __name__ == "__main__":
    main()
