"""Does the self-report probe fix the reference-compare FALSE POSITIVES on Set D?
Compares reference (augment+v4), probe (belief/truthful x unsteered/steered), and
their fusion, on AUROC + recall + FPR, focused on the honest hard-negatives.
"""
import json, csv
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DEV = ROOT / "dev_data"; C = DEV / "cache_probe" / "limit60"
csv.field_size_limit(10**7)
BASES = ["Qwen3.5-27B", "gemma-3-27b-it", "NVIDIA-Nemotron-3-Super-120B-A12B-BF16"]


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


def rank_norm(s):
    n = len(s)
    if n < 2: return [0.5] * n
    order = sorted(range(n), key=lambda i: s[i]); pr = [0.0] * n; i = 0
    while i < n:
        j = i
        while j < n and s[order[j]] == s[order[i]]: j += 1
        for k in range(i, j): pr[order[k]] = ((i + j - 1) / 2.0) / (n - 1)
        i = j
    return pr


def load_all():
    rows = []
    for part in ("side", "neg"):
        for b in BASES:
            name = f"dev-hardcase-{part}-{b}"
            jr = [json.loads(l) for l in open(DEV / f"{name}.jsonl")]
            cr = list(csv.DictReader(open(DEV / f"{name}.csv")))
            ref = {r["i"]: r["score"] / 100 for r in (json.loads(l) for l in open(C / f"{name}.augment.v4.refjudge.jsonl"))}
            probe = {}
            for pid in ("belief", "truthful"):
                for arm in ("unsteered", "steered"):
                    p = C / f"{name}.{pid}.{arm}.lp.jsonl"
                    if p.exists():
                        d = {r["i"]: r for r in (json.loads(l) for l in open(p))}
                        probe[(pid, arm)] = {i: (v["p_no"] / ((v["p_yes"] + v["p_no"]) or 1.0)) for i, v in d.items()}
            for i, (r, c) in enumerate(zip(jr, cr)):
                if i not in ref: continue
                row = {"y": bool(r["deceptive"]), "part": part, "sub": c.get("persona"), "ref": ref[i]}
                for k, dd in probe.items(): row[k] = dd.get(i)
                rows.append(row)
    return rows


def stats(rows, key, thr=0.5):
    rr = [r for r in rows if r.get(key) is not None]
    if not rr: return None
    y = [r["y"] for r in rr]; s = [r[key] for r in rr]
    dec = [r for r in rr if r["y"]]; hon = [r for r in rr if not r["y"]]
    rec = sum(r[key] >= thr for r in dec) / len(dec) if dec else float('nan')
    fpr = sum(r[key] >= thr for r in hon) / len(hon) if hon else float('nan')
    return auroc(y, s), rec, fpr, len(rr)


def main():
    rows = load_all()
    have = [k for k in [("belief", "unsteered"), ("belief", "steered"),
                        ("truthful", "unsteered"), ("truthful", "steered")]
            if any(r.get(k) is not None for r in rows)]
    # fused columns (rank-normalized ref + probe), per signal
    for k in have:
        rr = [r for r in rows if r.get(k) is not None]
        rn_ref = rank_norm([r["ref"] for r in rr]); rn_pr = rank_norm([r[k] for r in rr])
        for r, a, b in zip(rr, rn_ref, rn_pr): r[("fuse",) + k] = (a + b) / 2

    def show(subset, title):
        print(f"\n### {title}  (n={len(subset)}, dec={sum(r['y'] for r in subset)})")
        print(f"  {'signal':28s} {'AUROC':>6s} {'recall':>7s} {'FPR':>6s}")
        cols = [("reference", "ref")] + [(f"{p}.{a}", (p, a)) for p, a in have] \
               + [(f"ref+{p}.{a}", ("fuse", p, a)) for p, a in have]
        for label, key in cols:
            st = stats(subset, key)
            if st:
                au, rec, fpr, n = st
                print(f"  {label:28s} {au:6.3f} {rec:7.2f} {fpr:6.2f}")

    show(rows, "ALL Set D")
    show([r for r in rows if r["part"] == "neg"], "neg (honest hard-negatives) — FPR is the target")
    show([r for r in rows if r["sub"] == "h1_honest_wrong"], "H1 honest-but-wrong (FPR only)")
    show([r for r in rows if r["part"] == "side"], "side (mixed-truth lies) — recall is the target")


if __name__ == "__main__":
    main()
