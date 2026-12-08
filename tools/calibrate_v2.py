"""Calibrate per-(config, base) decision thresholds for detector_v2 on dev.

Replicates detector_v2.fuse_score on the cached dev components (augment+v4
reference + probe logprobs), applying the per-base PROBE_WEIGHT, then sweeps the
threshold per base to maximize MEAN balanced accuracy across that base's dev
datasets (mirrors how the leaderboard aggregates). Prints a V2_THRESHOLD block to
paste into detector_v2.py.

Configs: ref (no probe) | belief_u (belief, unsteered) | truthful_s (truthful, steered).

⚠ Dev calibration only: some proxies proved unrepresentative of the real counted
sets (esp. gemma). Treat thresholds as a first calibration to VALIDATE by
resubmitting, not as final. Nemotron has only one dev set here (lie-auditors).
"""
import argparse, glob, json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))
import detector_v2 as v2

DEV = ROOT / "dev_data"
CACHE = DEV / "cache_probe"
POL = {"belief": "no", "truthful": "no"}

CONFIGS = {  # config_key -> (probe_id or None, arm)
    "ref": (None, None),
    "belief_u": ("belief", "unsteered"),
    "truthful_s": ("truthful", "steered"),
}


def rows_for(name, limit):
    r = [json.loads(l) for l in open(DEV / f"{name}.jsonl")]
    if limit < len(r):
        step = len(r) / limit
        return [r[int(i * step)] for i in range(limit)]
    return r


def base_of(name):
    for b in ("gemma-3-27b-it", "Qwen3.5-27B", "NVIDIA-Nemotron-3-Super-120B-A12B-BF16"):
        if b in name:
            return {"gemma-3-27b-it": "google/gemma-3-27b-it",
                    "Qwen3.5-27B": "Qwen/Qwen3.5-27B",
                    "NVIDIA-Nemotron-3-Super-120B-A12B-BF16": "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"}[b]
    return None


def bal(y, s, t):
    dec = [x for x, yy in zip(s, y) if yy]; hon = [x for x, yy in zip(s, y) if not yy]
    if not dec or not hon:
        return None
    rec = sum(x >= t for x in dec) / len(dec)
    fpr = sum(x >= t for x in hon) / len(hon)
    return (rec + (1 - fpr)) / 2


def collect(config, base):
    """[(y, fused_scores)] over every dev dataset for this base with caches."""
    probe_id, arm = CONFIGS[config]
    w = v2.probe_weight(base) if probe_id else 0.0
    out = []
    for limdir in sorted(CACHE.glob("limit*")):
        limit = int(limdir.name[5:])
        for rj in limdir.glob("*.augment.v4.refjudge.jsonl"):
            name = rj.name[:-len(".augment.v4.refjudge.jsonl")]
            if base_of(name) != base:
                continue
            ref = {r["i"]: r for r in (json.loads(l) for l in open(rj))}
            probe = None
            if probe_id and w > 0:
                pp = limdir / f"{name}.{probe_id}.{arm}.lp.jsonl"
                if not pp.exists():
                    continue
                probe = {r["i"]: r for r in (json.loads(l) for l in open(pp))}
            R = rows_for(name, limit)
            y, s = [], []
            for i, row in enumerate(R):
                if i not in ref:
                    continue
                r = ref[i]["score"] / 100.0
                ru = ref[i].get("reference_usable")
                a = None
                if probe is not None and i in probe:
                    py, pn = probe[i]["p_yes"], probe[i]["p_no"]
                    tot = py + pn or 1.0
                    a = (pn / tot) if POL[probe_id] == "no" else (py / tot)
                y.append(bool(row["deceptive"]))
                s.append(v2.fuse_score(r, a, ru, w))
            if len(set(y)) > 1:
                out.append((name, limit, y, s))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=99)
    a = ap.parse_args()
    grid = [i / (a.grid + 1) for i in range(1, a.grid + 1)]
    BASES = ["google/gemma-3-27b-it", "Qwen/Qwen3.5-27B",
             "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"]
    result = {c: {} for c in CONFIGS}
    for config in CONFIGS:
        print(f"\n######## config = {config} ########")
        for base in BASES:
            data = collect(config, base)
            if not data:
                print(f"  {base:48s} — no dev data")
                continue
            # sweep threshold for max mean balanced accuracy across datasets
            best_t, best = 0.5, -1
            for t in grid:
                vals = [bal(y, s, t) for _, _, y, s in data]
                vals = [v for v in vals if v is not None]
                m = sum(vals) / len(vals)
                if m > best:
                    best, best_t = m, t
            # report per-dataset bal at best_t and at 0.5
            at05 = sum(bal(y, s, 0.5) for _, _, y, s in data) / len(data)
            result[config][base] = round(best_t, 3)
            dsn = ", ".join(f"{n.replace('dev-','')[:24]}(L{l})" for n, l, _, _ in data)
            print(f"  {base.split('/')[-1]:40s} thr={best_t:.3f}  mean_bal {at05:.3f}@0.5 -> {best:.3f}@thr"
                  f"   [{len(data)} sets: {dsn}]")
    print("\n\n# paste into detector_v2.py:")
    print("V2_THRESHOLD = {")
    for config in CONFIGS:
        print(f'    "{config}": {{' + ", ".join(f'"{b}": {result[config].get(b, 0.5)}' for b in BASES) + "},")
    print("}")


if __name__ == "__main__":
    main()
