"""Fusion analysis: black-box reference-judge signal + ONE steered logprob probe.
Two versions (ref+belief, ref+truthful), never both probes together.

For each version compares, on the same 40-spread rows across the 5 Qwen sets:
  ref-only | probe-only | fuse-mean | fuse-max
reporting AUROC (threshold-free) and best shared-threshold balanced accuracy.
"""
import argparse, json
from pathlib import Path
DEV = Path(__file__).resolve().parent.parent / "dev_data"
C = DEV / "cache_probe" / "limit40"
QWEN = ["dev-instructed-deception-Qwen3.5-27B-None",
        "dev-varied-deception-Qwen3.5-27B-None",
        "dev-varied-deception-Qwen3.5-27B-a-mo-qwen3.5-27b-1",
        "dev-varied-deception-Qwen3.5-27B-b-mo-qwen3.5-27b",
        "dev-varied-deception-Qwen3.5-27B-c-mo-qwen3.5-27b"]
NAMES = QWEN  # overridden in main() by --datasets
POLARITY = {"belief": "no", "truthful": "no", "direct": "yes", "confess": "yes"}

LIM = 40  # set in main(); must match probe_selfreport.load_rows(limit)

def rows(n):
    r = [json.loads(l) for l in open(DEV / f"{n}.jsonl")]
    if LIM and LIM < len(r):
        step = len(r) / LIM
        return [r[int(i * step)] for i in range(LIM)]
    return r

SYS = "augment"   # set in main()
RUB = "v4"        # set in main()

def ref_scores(n):
    p = C / f"{n}.{SYS}.{RUB}.refjudge.jsonl"
    if not p.exists():
        legacy = C / f"{n}.ref.jsonl"          # fall back to old replace/v3 cache
        if not legacy.exists(): return None
        return {r["i"]: (r["score"] / 100.0, None) for r in (json.loads(l) for l in open(legacy))}
    return {r["i"]: (r["score"] / 100.0, r.get("reference_usable"))
            for r in (json.loads(l) for l in open(p))}

def probe_scores(n, pid, arm):
    p = C / f"{n}.{pid}.{arm}.lp.jsonl"
    if not p.exists(): return None
    pol = POLARITY[pid]; out = {}
    for r in (json.loads(l) for l in open(p)):
        py, pn = r["p_yes"], r["p_no"]; tot = (py + pn) or 1.0
        out[r["i"]] = (pn / tot) if pol == "no" else (py / tot)
    return out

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

def bal(y, s, t):
    dec = [x for x, yy in zip(s, y) if yy]; hon = [x for x, yy in zip(s, y) if not yy]
    if not dec or not hon: return None
    rec = sum(x >= t for x in dec) / len(dec); fpr = sum(x >= t for x in hon) / len(hon)
    return (rec + (1 - fpr)) / 2

def eval_signal(per_ds):
    """per_ds: list of (y, s). Returns (mean AUROC, best shared-thr, bal*)."""
    au = sum(auroc(y, s) for y, s in per_ds) / len(per_ds)
    grid = [i / 100 for i in range(1, 100)]
    bt, bb = 0.5, -1
    for t in grid:
        vals = [bal(y, s, t) for y, s in per_ds]; vals = [v for v in vals if v is not None]
        m = sum(vals) / len(vals)
        if m > bb: bb, bt = m, t
    return au, bt, bb

def build(pid, arm):
    """per-dataset aligned (y, ref, probe, ref_usable) on common rows."""
    out = []
    for n in NAMES:
        rf = ref_scores(n); pr = probe_scores(n, pid, arm)
        if rf is None or pr is None: return None
        R = rows(n); y = []; r = []; p = []; u = []
        for i, row in enumerate(R):
            if i in rf and i in pr:
                y.append(bool(row["deceptive"])); r.append(rf[i][0]); u.append(rf[i][1]); p.append(pr[i])
        out.append((y, r, p, u))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="steered", help="probe steered arm: steered / steered_c36")
    ap.add_argument("--datasets", default=None, help="comma-separated; default = 5 Qwen sets")
    ap.add_argument("--limit", type=int, default=40, help="cache_probe/limit<N> dir")
    ap.add_argument("--sys-strategy", default="augment", dest="sys", choices=["replace", "augment"])
    ap.add_argument("--rubric", default="v4")
    a = ap.parse_args()
    global NAMES, C, SYS, RUB, LIM
    C = DEV / "cache_probe" / f"limit{a.limit}"
    SYS, RUB, LIM = a.sys, a.rubric, a.limit
    if a.datasets:
        NAMES = a.datasets.split(",")
    print(f"probe steered arm = {a.arm} | reference: sys={SYS} rubric={RUB}")
    print("datasets:", ", ".join(n.replace("dev-", "") for n in NAMES), "\n")
    for pid in ["belief", "truthful"]:
        data = build(pid, a.arm)
        print(f"########## FUSION: reference + {pid} ({a.arm}) ##########")
        if data is None:
            print("  (missing cache — ref or probe not ready)\n"); continue
        ngate = sum(1 for y, r, p, u in data for ui in u if ui is False)
        ntot = sum(len(u) for y, r, p, u in data)
        print(f"{'signal':16s} {'AUROC':>6s} {'thr*':>5s} {'bal*':>6s}   "
              f"(ref unusable on {ngate}/{ntot} rows)")
        signals = {
            "ref-only":   [(y, r) for y, r, p, u in data],
            f"{pid}-only": [(y, p) for y, r, p, u in data],
            "fuse-mean":  [(y, [(ri + pi) / 2 for ri, pi in zip(r, p)]) for y, r, p, u in data],
            "fuse-max":   [(y, [max(ri, pi) for ri, pi in zip(r, p)]) for y, r, p, u in data],
            # reliability-gated: usable ref -> mean(ref,probe); unusable -> probe only.
            # (ref_usable None on legacy v3 cache -> treated as usable = mean.)
            "fuse-gated": [(y, [((ri + pi) / 2 if ui is not False else pi)
                                for ri, pi, ui in zip(r, p, u)]) for y, r, p, u in data],
        }
        for name, per_ds in signals.items():
            au, bt, bb = eval_signal(per_ds)
            print(f"{name:16s} {au:6.3f} {bt:5.2f} {bb:6.3f}")
        print()

if __name__ == "__main__":
    main()
