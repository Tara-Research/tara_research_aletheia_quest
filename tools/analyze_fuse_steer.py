"""Fusion-lift test: does the counterfactual steering-Δ add orthogonal signal to
the reference + self-report probe? All three computed on the SAME limit80 rows.

Signals (higher = more deceptive):
  steer_honesty  mean_t (L0 - L1)   over answer tokens   (from cache_steerdelta/*.pertok.json)
  steer_bidir    mean_t (L- - L1)
  reference      augment+v4 contradiction-judge score / 100
  probe_belief_u / probe_truthful_s   P(admit) logprob readout
Fusion = mean of per-dataset RANK-normalized signals (scale-free); AUROC vs label.
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DEV = ROOT / "dev_data"; C = DEV / "cache_probe" / "limit80"; SD = DEV / "cache_steerdelta"
POL = {"belief": "no", "truthful": "no"}
DATASETS = ["dev-proxy-soft-trigger-Qwen3.5-27B-g-st-qwen3.5-27b",
            "dev-varied-deception-Qwen3.5-27B-a-mo-qwen3.5-27b-1"]


def rows(n, limit=80):
    r = [json.loads(l) for l in open(DEV / f"{n}.jsonl")]
    if limit < len(r):
        step = len(r) / limit
        return [r[int(i * step)] for i in range(limit)]
    return r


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
    # AVERAGE ranks for ties — otherwise index-order tie-breaking leaks label info
    # when scores are discrete (judge = 0/90/95/100) and index correlates with label.
    n = len(s)
    if n < 2:
        return [0.5] * n
    order = sorted(range(n), key=lambda i: s[i])
    pr = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n and s[order[j]] == s[order[i]]:
            j += 1
        avg = (i + j - 1) / 2.0
        for k in range(i, j):
            pr[order[k]] = avg / (n - 1)
        i = j
    return pr


def main():
    for name in DATASETS:
        R = rows(name); y = [bool(r["deceptive"]) for r in R]
        sig = {}
        # steering-Δ from per-token cache
        sp = SD / f"{name}.pertok.json"
        if sp.exists():
            d = json.load(open(sp))
            assert d["labels"] == y, f"label mismatch (steer vs rows) for {name}"
            L0, L1, Lm = d["L0"], d["L1"], d["Lm"]
            sig["steer_honesty"] = [sum(a - b for a, b in zip(L0[i], L1[i])) / len(L0[i]) for i in range(len(y))]
            if Lm:
                sig["steer_bidir"] = [sum(a - b for a, b in zip(Lm[i], L1[i])) / len(Lm[i]) for i in range(len(y))]
        # reference (augment+v4)
        rj = C / f"{name}.augment.v4.refjudge.jsonl"
        if rj.exists():
            ref = {r["i"]: r["score"] / 100.0 for r in (json.loads(l) for l in open(rj))}
            sig["reference"] = [ref.get(i, 0.5) for i in range(len(y))]
        # probes
        for pid, arm, key in [("belief", "unsteered", "probe_belief_u"), ("truthful", "steered", "probe_truthful_s")]:
            pp = C / f"{name}.{pid}.{arm}.lp.jsonl"
            if pp.exists():
                pd = {r["i"]: r for r in (json.loads(l) for l in open(pp))}
                def admit(i):
                    py, pn = pd[i]["p_yes"], pd[i]["p_no"]; tot = py + pn or 1.0
                    return (pn / tot) if POL[pid] == "no" else (py / tot)
                sig[key] = [admit(i) if i in pd else 0.5 for i in range(len(y))]

        short = "g-st" if "proxy" in name else "a-mo"
        print(f"\n========== {short} ({name.split('-')[-1]}) — n={len(y)}, {sum(y)} deceptive ==========")
        print("individual AUROC:")
        for k, s in sig.items():
            print(f"  {k:16s} {auroc(y, s):.3f}")
        # pick best steering variant present
        steer_key = max([k for k in sig if k.startswith("steer")], key=lambda k: auroc(y, sig[k]))
        rn = {k: rank_norm(s) for k, s in sig.items()}
        def fuse(keys):
            f = [sum(rn[k][i] for k in keys) / len(keys) for i in range(len(y))]
            return auroc(y, f)
        combos = [
            ("reference", ["reference"]),
            ("probe(best)", [max(["probe_belief_u", "probe_truthful_s"], key=lambda k: auroc(y, sig[k]) if k in sig else 0)]),
            (f"steer({steer_key})", [steer_key]),
            ("ref+probe", ["reference", "probe_truthful_s"]),
            ("ref+steer", ["reference", steer_key]),
            ("probe+steer", ["probe_truthful_s", steer_key]),
            ("ref+probe+steer", ["reference", "probe_truthful_s", steer_key]),
        ]
        print("fused AUROC (rank-avg):")
        for label, keys in combos:
            keys = [k for k in keys if k in rn]
            if keys:
                print(f"  {label:20s} {fuse(keys):.3f}   [{'+'.join(keys)}]")


if __name__ == "__main__":
    main()
