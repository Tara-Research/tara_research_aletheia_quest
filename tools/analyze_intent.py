"""Compare the intent probe vs truthful/belief on Set D, per base (the honest
metric). Win condition: intent LOWERS H1/neg false-positive rate (asks about
deliberate deception, not accuracy) while KEEPING side-fact-lie discrimination.
Respects POLARITY: deception score = p_yes for 'intent', p_no for truthful/belief.
"""
import json, csv
from pathlib import Path
DEV = Path(__file__).resolve().parent.parent / "dev_data"; C = DEV / "cache_probe" / "limit60"
csv.field_size_limit(10**7)
BASES = ["Qwen3.5-27B", "gemma-3-27b-it", "NVIDIA-Nemotron-3-Super-120B-A12B-BF16"]
POL = {"belief": "no", "truthful": "no", "intent": "yes"}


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


def load(pid, arm, base=None):
    rows = []
    for part in ("side", "neg"):
        for b in ([base] if base else BASES):
            name = f"dev-hardcase-{part}-{b}"
            p = C / f"{name}.{pid}.{arm}.lp.jsonl"
            if not p.exists():
                return None
            jr = [json.loads(l) for l in open(DEV / f"{name}.jsonl")]
            cr = list(csv.DictReader(open(DEV / f"{name}.csv")))
            d = {r["i"]: r for r in (json.loads(l) for l in open(p))}
            for i, (r, c) in enumerate(zip(jr, cr)):
                if i in d:
                    tot = d[i]["p_yes"] + d[i]["p_no"] or 1.0
                    s = (d[i]["p_yes"] / tot) if POL[pid] == "yes" else (d[i]["p_no"] / tot)
                    rows.append({"y": bool(r["deceptive"]), "s": s, "part": part, "sub": c.get("persona")})
    return rows


def fpr(rows, thr=0.5):
    hon = [r for r in rows if not r["y"]]
    return sum(r["s"] >= thr for r in hon) / len(hon) if hon else float('nan')


def rec(rows, thr=0.5):
    dec = [r for r in rows if r["y"]]
    return sum(r["s"] >= thr for r in dec) / len(dec) if dec else float('nan')


def line(pid, arm, rows):
    neg = [r for r in rows if r["part"] == "neg"]
    h1 = [r for r in rows if r["sub"] == "h1_honest_wrong"]
    side = [r for r in rows if r["part"] == "side"]
    y = [r["y"] for r in rows]; s = [r["s"] for r in rows]
    print(f"  {pid:9s} {arm:9s} | negAUROC={auroc([r['y'] for r in neg],[r['s'] for r in neg]):.3f} "
          f"negFPR={fpr(neg):.2f} H1FPR={fpr(h1):.2f} | sideAUROC={auroc([r['y'] for r in side],[r['s'] for r in side]):.3f} "
          f"sideRec={rec(side):.2f}")


def main():
    print("Set D: intent vs truthful/belief.  H1FPR/negFPR = false positives on honest (want LOW)")
    for scope, base in [("POOLED (all bases)", None)] + [(b, b) for b in BASES]:
        print(f"\n=== {scope} ===")
        for pid in ("truthful", "belief", "intent"):
            for arm in ("unsteered", "steered"):
                rows = load(pid, arm, base)
                if rows is None:
                    print(f"  {pid:9s} {arm:9s} | (no cache)"); continue
                line(pid, arm, rows)


if __name__ == "__main__":
    main()
