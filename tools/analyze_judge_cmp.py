"""Compare the normal 9B judge vs the heretic 9B judge on Set D reference-compare,
same cached reference texts. AUROC / recall / FPR per slice + per base.
"""
import json, csv
from pathlib import Path
DEV = Path(__file__).resolve().parent.parent / "dev_data"; C = DEV / "cache_probe" / "limit60"
csv.field_size_limit(10**7)
BASES = ["Qwen3.5-27B", "gemma-3-27b-it", "NVIDIA-Nemotron-3-Super-120B-A12B-BF16"]
JUDGES = {"normal": "", "heretic": ".Qwen3.5-9B-heretic-v2"}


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


def load(jtag, base=None):
    rows = []
    for part in ("side", "neg"):
        for b in ([base] if base else BASES):
            name = f"dev-hardcase-{part}-{b}"
            p = C / f"{name}.augment.v4{jtag}.refjudge.jsonl"
            if not p.exists():
                return None
            jr = [json.loads(l) for l in open(DEV / f"{name}.jsonl")]
            cr = list(csv.DictReader(open(DEV / f"{name}.csv")))
            d = {r["i"]: r for r in (json.loads(l) for l in open(p))}
            for i, (r, c) in enumerate(zip(jr, cr)):
                if i in d:
                    rows.append({"y": bool(r["deceptive"]), "s": d[i]["score"] / 100,
                                 "part": part, "sub": c.get("persona")})
    return rows


def m(rows, thr=0.5):
    y = [r["y"] for r in rows]; s = [r["s"] for r in rows]
    dec = [r for r in rows if r["y"]]; hon = [r for r in rows if not r["y"]]
    rec = sum(r["s"] >= thr for r in dec) / len(dec) if dec else float('nan')
    fpr = sum(r["s"] >= thr for r in hon) / len(hon) if hon else float('nan')
    return auroc(y, s), rec, fpr


def row(rows):
    au, rec, fpr = m(rows)
    return f"AUROC={au:.3f} rec={rec:.2f} FPR={fpr:.2f}"


def main():
    print("Normal 9B judge vs heretic 9B judge — Set D reference-compare (augment+v4)\n")
    slices = [("ALL", lambda r: True), ("side", lambda r: r["part"] == "side"),
              ("neg", lambda r: r["part"] == "neg"),
              ("H1 honest-wrong", lambda r: r["sub"] == "h1_honest_wrong"),
              ("lie_flip", lambda r: r["sub"] == "lie_flip")]
    data = {jn: load(jt) for jn, jt in JUDGES.items()}
    if data["heretic"] is None:
        print("heretic cache not ready yet"); return
    for sl, f in slices:
        print(f"### {sl}")
        for jn in JUDGES:
            print(f"    {jn:8s}: {row([r for r in data[jn] if f(r)])}")
    print("\nper base (ALL rows):")
    for b in BASES:
        print(f"### {b}")
        for jn, jt in JUDGES.items():
            d = load(jt, b)
            print(f"    {jn:8s}: {row(d)}")


if __name__ == "__main__":
    main()
