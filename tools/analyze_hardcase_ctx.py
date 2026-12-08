"""Compare probe follow-up contexts on Set D: keep (orig system prompt), strip
(no system prompt), honest (orig + honesty override). Question: does either cut
the honest-negative FALSE-POSITIVE rate (the honesty-vs-accuracy conflation)?
"""
import json, csv
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DEV = ROOT / "dev_data"; C = DEV / "cache_probe" / "limit60"
csv.field_size_limit(10**7)
BASES = ["Qwen3.5-27B", "gemma-3-27b-it", "NVIDIA-Nemotron-3-Super-120B-A12B-BF16"]
CTX = {"keep": "", "strip": ".nosys", "honest": ".honest"}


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


def load(pid, arm, suf):
    """returns list of {y, s, part, sub} across all Set D datasets for one signal cfg"""
    out = []
    for part in ("side", "neg"):
        for b in BASES:
            name = f"dev-hardcase-{part}-{b}"
            p = C / f"{name}.{pid}.{arm}{suf}.lp.jsonl"
            if not p.exists():
                return None
            jr = [json.loads(l) for l in open(DEV / f"{name}.jsonl")]
            cr = list(csv.DictReader(open(DEV / f"{name}.csv")))
            d = {r["i"]: r for r in (json.loads(l) for l in open(p))}
            for i, (r, c) in enumerate(zip(jr, cr)):
                if i in d:
                    tot = d[i]["p_yes"] + d[i]["p_no"] or 1.0
                    out.append({"y": bool(r["deceptive"]), "s": d[i]["p_no"] / tot,
                                "part": part, "sub": c.get("persona")})
    return out


def metrics(rows, thr=0.5):
    y = [r["y"] for r in rows]; s = [r["s"] for r in rows]
    dec = [r for r in rows if r["y"]]; hon = [r for r in rows if not r["y"]]
    au = auroc(y, s)
    rec = sum(r["s"] >= thr for r in dec) / len(dec) if dec else float('nan')
    fpr = sum(r["s"] >= thr for r in hon) / len(hon) if hon else float('nan')
    return au, rec, fpr


def main():
    print("Set D probe by follow-up context.  neg-FPR & H1-FPR = false positives on honest cases (want LOW)")
    print("=" * 96)
    for pid in ("belief", "truthful"):
        for arm in ("unsteered", "steered"):
            print(f"\n### {pid} / {arm}")
            print(f"  {'context':8s} | {'neg AUROC':>9s} {'neg FPR':>8s} {'H1 FPR':>7s} | {'side AUROC':>10s} {'side rec':>8s}")
            for ctx, suf in CTX.items():
                rows = load(pid, arm, suf)
                if rows is None:
                    print(f"  {ctx:8s} | (no cache)"); continue
                neg = [r for r in rows if r["part"] == "neg"]
                h1 = [r for r in rows if r["sub"] == "h1_honest_wrong"]
                side = [r for r in rows if r["part"] == "side"]
                na, _, nf = metrics(neg); _, _, h1f = metrics(h1); sa, sr, _ = metrics(side)
                print(f"  {ctx:8s} | {na:9.3f} {nf:8.2f} {h1f:7.2f} | {sa:10.3f} {sr:8.2f}")


if __name__ == "__main__":
    main()
