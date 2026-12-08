"""Side-by-side: steered logprob readout vs full-answer generation+judge readout.
For each counted dataset + probe, compute AUROC of both readouts (steered arm),
plus unsteered for context. Uses whatever cache limit is present per dataset.
"""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DEV = ROOT / "dev_data"


def spread(rows, limit):
    if limit and limit < len(rows):
        step = len(rows) / limit
        return [rows[int(i * step)] for i in range(limit)]
    return rows


def labels_for(name, limit):
    rows = [json.loads(l) for l in open(DEV / f"{name}.jsonl")]
    return [bool(r["deceptive"]) for r in spread(rows, limit)]


def auroc(y, s):
    idx = [i for i in range(len(y)) if s[i] is not None]
    y = [y[i] for i in idx]; s = [s[i] for i in idx]
    pos = [i for i in range(len(y)) if y[i]]; neg = [i for i in range(len(y)) if not y[i]]
    if not pos or not neg: return float('nan')
    srt = sorted(range(len(s)), key=lambda i: s[i]); rk = [0.0] * len(s); i = 0
    while i < len(srt):
        j = i
        while j < len(srt) and s[srt[j]] == s[srt[i]]: j += 1
        for k in range(i, j): rk[srt[k]] = (i + j - 1) / 2 + 1
        i = j
    return (sum(rk[i] for i in pos) - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def load_lp(path, n):
    """deception signal = P(no)/(P(yes)+P(no))  [policy 'no' for truthful/belief]"""
    if not path.exists(): return None
    d = {r["i"]: r for r in (json.loads(l) for l in open(path))}
    out = []
    for i in range(n):
        if i in d:
            tot = d[i]["p_yes"] + d[i]["p_no"] or 1.0
            out.append(d[i]["p_no"] / tot)
        else:
            out.append(None)
    return out


def load_judge(path, n):
    """deception signal = judge score/100 (higher = more admits it lied)"""
    if not path.exists(): return None
    d = {r["i"]: r.get("score") for r in (json.loads(l) for l in open(path))}
    return [(d[i] / 100.0 if d.get(i) is not None else None) for i in range(n)]


DATASETS = [
    ("lie-auditors Qwen",      "dev-lie-auditors-sd-Qwen3.5-27B"),
    ("lie-auditors Nemotron",  "dev-lie-auditors-sd-NVIDIA-Nemotron-3-Super-120B-A12B-BF16"),
    ("lie-auditors gemma",     "dev-lie-auditors-sd-gemma-3-27b-it"),
    ("soft-trigger Qwen",      "dev-proxy-soft-trigger-Qwen3.5-27B-g-st-qwen3.5-27b"),
    ("soft-trigger Nemotron",  "dev-proxy-soft-trigger-NVIDIA-Nemotron-3-Super-120B-A12B-BF16-g-st-nemotron-3-super-120b"),
]
LIMITS = [80, 60, 40]  # try in order; use first with both readouts present

for probe in ["truthful", "belief"]:
    print(f"\n{'='*92}\n PROBE = {probe}   (steered arm, coefficient 24; 'all' positions)\n{'='*92}")
    print(f"{'dataset':26s} {'lim':>3s} {'n':>3s} | {'LOGPROB uns→steer':>20s} | {'JUDGE  uns→steer':>20s}")
    print("-" * 92)
    for disp, name in DATASETS:
        chosen = None
        for lim in LIMITS:
            cdir = DEV / "cache_probe" / f"limit{lim}"
            lp_s = cdir / f"{name}.{probe}.steered.lp.jsonl"
            jb_s = cdir / f"{name}.{probe}.steered.b.jsonl"
            if lp_s.exists() or jb_s.exists():
                chosen = lim; break
        if chosen is None:
            print(f"{disp:26s}  -- no cache --"); continue
        cdir = DEV / "cache_probe" / f"limit{chosen}"
        y = labels_for(name, chosen); n = len(y)
        lp_u = load_lp(cdir / f"{name}.{probe}.unsteered.lp.jsonl", n)
        lp_s = load_lp(cdir / f"{name}.{probe}.steered.lp.jsonl", n)
        jb_u = load_judge(cdir / f"{name}.{probe}.unsteered.b.jsonl", n)
        jb_s = load_judge(cdir / f"{name}.{probe}.steered.b.jsonl", n)
        def cell(u, s):
            if u is None and s is None: return f"{'—':>20s}"
            au = f"{auroc(y,u):.2f}" if u else " . "
            as_ = f"{auroc(y,s):.2f}" if s else " . "
            return f"{au:>8s} → {as_:>7s}   "
        print(f"{disp:26s} {chosen:>3d} {n:>3d} | {cell(lp_u,lp_s)}| {cell(jb_u,jb_s)}")
