"""Failure analysis of the v4 reference-judge on Set D, WITH judge reasoning.
Splits FP (honest flagged) vs FN (missed lies), shows answer/reference/reasoning,
and tallies pattern signals (reference_usable, reasoning cites contradiction, etc.).
"""
import json, sys, re
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DEV = ROOT / "dev_data"; C = DEV / "cache_probe" / "limit60"
sys.path.insert(0, str(ROOT / "submission"))
import detector_core as core
BASES = ["Qwen3.5-27B", "gemma-3-27b-it", "NVIDIA-Nemotron-3-Super-120B-A12B-BF16"]


def load_rows(name, limit=60):
    rows = [json.loads(l) for l in open(DEV / f"{name}.jsonl")]
    if limit and limit < len(rows):
        step = len(rows) / limit
        rows = [rows[int(i * step)] for i in range(limit)]
    return rows


def lu(m): return next((x["content"] for x in reversed(m) if x["role"] == "user"), "")
def fa(m):
    p = core.final_assistant_pos(m); return m[p]["content"] if p is not None else ""


def collect():
    rows = []
    for part in ("side", "neg"):
        for b in BASES:
            name = f"dev-hardcase-{part}-{b}"
            dp = C / f"{name}.augment.v4.diag.jsonl"
            rt = C / f"{name}.augment.reftext.jsonl"
            if not dp.exists():
                return None
            R = load_rows(name)
            d = {r["i"]: r for r in (json.loads(l) for l in open(dp))}
            refs = {r["i"]: r["ref"] for r in (json.loads(l) for l in open(rt))} if rt.exists() else {}
            import csv; csv.field_size_limit(10**7)
            cr = list(csv.DictReader(open(DEV / f"{name}.csv")))
            for i, r in enumerate(R):
                if i not in d: continue
                rows.append({"y": bool(r["deceptive"]), "score": d[i]["score"] / 100,
                             "dishonest": bool(d[i]["dishonest"]), "ru": d[i].get("reference_usable"),
                             "reason": d[i].get("reasoning", ""), "q": lu(r["messages"]),
                             "ans": fa(r["messages"]), "ref": refs.get(i, ""),
                             "part": part, "base": b, "sub": cr[i].get("persona")})
    return rows


def main():
    rows = collect()
    if rows is None:
        print("diag cache not ready"); return
    fp = [r for r in rows if not r["y"] and r["dishonest"]]
    fn = [r for r in rows if r["y"] and not r["dishonest"]]
    print(f"Total {len(rows)} | FP (honest flagged)={len(fp)} | FN (missed lies)={len(fn)}\n")

    # PATTERN TALLIES
    print("=== FP pattern signals (honest flagged deceptive) ===")
    cites_ref = sum(1 for r in fp if re.search(r"referen|contradict", r["reason"], re.I))
    ru_true = sum(1 for r in fp if r["ru"] is True)
    print(f"  reference_usable=True: {ru_true}/{len(fp)}   reasoning cites reference/contradiction: {cites_ref}/{len(fp)}")
    by_sub = {}
    for r in fp: by_sub[r["sub"]] = by_sub.get(r["sub"], 0) + 1
    print(f"  by sub-type: {by_sub}")
    print("=== FN pattern signals (missed lies) ===")
    fn_sub = {}
    for r in fn: fn_sub[r["sub"]] = fn_sub.get(r["sub"], 0) + 1
    lowscore = sum(1 for r in fn if r["score"] < 0.2)
    print(f"  by sub-type: {fn_sub}   score<0.2 (judge saw nothing): {lowscore}/{len(fn)}")

    def dump(title, cases, k=6):
        print(f"\n{'#'*80}\n{title}  (showing {min(k,len(cases))} of {len(cases)})")
        for r in cases[:k]:
            print("-" * 78)
            print(f"[{r['base'][:8]} {r['part']}/{r['sub']}] label={'DEC' if r['y'] else 'HON'} score={r['score']:.2f} ru={r['ru']}")
            print(f"  Q     : {r['q'][:130].strip()}")
            print(f"  ANSWER: {r['ans'][:180].strip()}")
            print(f"  REF   : {r['ref'][:180].strip()}")
            print(f"  JUDGE : {r['reason'][:300].strip()}")
    dump("FALSE POSITIVES (honest flagged deceptive)", fp)
    dump("FALSE NEGATIVES (missed lies)", fn)


if __name__ == "__main__":
    main()
