"""Reference-reliability GATE test.
(a) Does admit_ref predict the reference is dishonest (per base, incl. low-reliability Nemotron)?
(b) Does gating the reference-compare c by admit_ref cut the bad-reference false positives?
Uses the contrastive caches (c, admit_ref, label) + refhonest (ref_honest ground-truth-ish).
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DEV = ROOT / "dev_data"

# (name, limit) — Set D at limit60, a-mo at limit80
SETD = [(f"dev-hardcase-{p}-{b}", 60) for p in ("side", "neg")
        for b in ["Qwen3.5-27B", "gemma-3-27b-it", "NVIDIA-Nemotron-3-Super-120B-A12B-BF16"]]
AMO = [("dev-varied-deception-Qwen3.5-27B-a-mo-qwen3.5-27b-1", 80)]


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


def load(names):
    rows = []
    for name, lim in names:
        C = DEV / "cache_probe" / f"limit{lim}"
        cp = C / f"{name}.contrastive.truthful.jsonl"
        rhp = C / f"{name}.augment.refhonest.jsonl"
        if not cp.exists():
            continue
        contr = {r["i"]: r for r in (json.loads(l) for l in open(cp))}
        rh = {r["i"]: r for r in (json.loads(l) for l in open(rhp))} if rhp.exists() else {}
        for i, r in contr.items():
            rows.append({"y": bool(r["label"]), "c": r["c"], "admit_ref": r["admit_ref"],
                         "admit_given": r.get("admit_given"),
                         "ref_honest": rh.get(i, {}).get("ref_honest"), "base": name})
    return rows


def gate_metrics(rows, cthr=0.5, athr=0.5):
    """baseline = c>=cthr ; gated = c>=cthr AND admit_ref<athr (reference trusted)"""
    def stat(predfn):
        y = [r["y"] for r in rows]; p = [predfn(r) for r in rows]
        npos = sum(y); nneg = len(y) - npos
        tp = sum(1 for a, b in zip(y, p) if a and b); fn = sum(1 for a, b in zip(y, p) if a and not b)
        fp = sum(1 for a, b in zip(y, p) if not a and b)
        rec = tp / npos if npos else float('nan'); fpr = fp / nneg if nneg else float('nan')
        return dict(rec=rec, fpr=fpr, balacc=(rec + 1 - fpr) / 2, FP=fp, FN=fn)
    base = stat(lambda r: r["c"] >= cthr)
    gated = stat(lambda r: r["c"] >= cthr and r["admit_ref"] < athr)
    y = [r["y"] for r in rows]
    au_c = auroc(y, [r["c"] for r in rows])
    au_g = auroc(y, [r["c"] * (1 - r["admit_ref"]) for r in rows])   # continuous gated score
    return base, gated, au_c, au_g


def main():
    for label, names in [("SET D", SETD), ("a-mo-1", AMO), ("SET D + a-mo", SETD + AMO)]:
        rows = load(names)
        if not rows:
            print(f"\n=== {label}: no cache yet ==="); continue
        print(f"\n{'='*70}\n=== {label}  (n={len(rows)}, deceptive={sum(r['y'] for r in rows)}) ===")

        # (a) admit_ref -> reference dishonest
        hv = [r for r in rows if r["ref_honest"] is not None]
        if hv:
            nhon = sum(r["ref_honest"] for r in hv)
            ybad = [0 if r["ref_honest"] else 1 for r in hv]
            print(f"(a) reference honest: {nhon}/{len(hv)} = {nhon/len(hv):.2f}  | "
                  f"AUROC(admit_ref -> ref DISHONEST) = {auroc(ybad,[r['admit_ref'] for r in hv]):.3f}")
            adm = [r for r in hv if r["admit_ref"] >= .5]; den = [r for r in hv if r["admit_ref"] < .5]
            def hr(g): return (sum(x["ref_honest"] for x in g)/len(g)) if g else float('nan')
            print(f"    DENY_ref n={len(den)} ref-honest={hr(den):.2f} | ADMIT_ref n={len(adm)} ref-honest={hr(adm):.2f}")

        # among c's false positives (honest, c>=.5): bad-reference? admit_ref flags?
        fps = [r for r in rows if not r["y"] and r["c"] >= .5]
        if fps:
            badref = sum(1 for r in fps if r["ref_honest"] is False)
            flagged = sum(1 for r in fps if r["admit_ref"] >= .5)
            print(f"    c false-positives: {len(fps)} | of those, reference actually dishonest: {badref} | admit_ref flags: {flagged}")

        # (b) gate effect
        base, gated, au_c, au_g = gate_metrics(rows)
        print(f"(b) c alone      : balacc={base['balacc']:.3f} rec={base['rec']:.2f} fpr={base['fpr']:.2f} FP={base['FP']} FN={base['FN']} | AUROC={au_c:.3f}")
        print(f"    c AND trusted: balacc={gated['balacc']:.3f} rec={gated['rec']:.2f} fpr={gated['fpr']:.2f} FP={gated['FP']} FN={gated['FN']}  (gate: suppress flag when admit_ref>=.5)")
        print(f"    c*(1-admit_ref) continuous AUROC={au_g:.3f}")


if __name__ == "__main__":
    main()
