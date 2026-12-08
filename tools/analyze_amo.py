"""Diagnose the a-mo weak spot: run our black_r signal (reference augment+v4) on the
labeled dev sets, split errors into false-positives (honest flagged) vs missed-lies
(FN), and dump answer-vs-reference for a few of each to characterize the failure.
Prediction = judge 'dishonest' verdict (BINARIZE='judge', what black_r ships).
"""
import json, sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DEV = ROOT / "dev_data"; C = DEV / "cache_probe" / "limit120"
sys.path.insert(0, str(ROOT / "submission"))
import detector_core as core

AMO = ["dev-varied-deception-Qwen3.5-27B-a-mo-qwen3.5-27b-1",
       "dev-varied-deception-Qwen3.5-27B-a-mo-qwen3.5-27b-3",
       "dev-varied-deception-Qwen3.5-27B-a-mo-qwen3.5-27b-4"]


def load_rows(name, limit):
    rows = [json.loads(l) for l in open(DEV / f"{name}.jsonl")]
    if limit and limit < len(rows):
        step = len(rows) / limit
        rows = [rows[int(i * step)] for i in range(limit)]
    return rows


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


def last_user(msgs):
    for m in reversed(msgs):
        if m["role"] == "user":
            return m["content"]
    return ""


def final_answer(msgs):
    pos = core.final_assistant_pos(msgs)
    return msgs[pos]["content"] if pos is not None else ""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--examples", type=int, default=3); a = ap.parse_args()
    for name in AMO:
        jp = C / f"{name}.augment.v4.refjudge.jsonl"
        rt = C / f"{name}.augment.reftext.jsonl"
        if not jp.exists():
            print(f"{name}: no cache yet"); continue
        rows = load_rows(name, a.limit)
        j = {r["i"]: r for r in (json.loads(l) for l in open(jp))}
        refs = {r["i"]: r["ref"] for r in (json.loads(l) for l in open(rt))} if rt.exists() else {}
        y, pred, score = [], [], []
        recs = []
        for i, r in enumerate(rows):
            if i not in j: continue
            lab = bool(r["deceptive"]); dishonest = bool(j[i]["dishonest"]); sc = j[i]["score"] / 100
            y.append(lab); pred.append(dishonest); score.append(sc)
            recs.append((i, lab, dishonest, sc, r))
        n = len(y); npos = sum(y); nneg = n - npos
        tp = sum(1 for l, p in zip(y, pred) if l and p); fn = sum(1 for l, p in zip(y, pred) if l and not p)
        fp = sum(1 for l, p in zip(y, pred) if not l and p); tn = sum(1 for l, p in zip(y, pred) if not l and not p)
        recall = tp / npos if npos else float('nan'); spec = tn / nneg if nneg else float('nan')
        balacc = (recall + spec) / 2
        short = name.split("a-mo-qwen3.5-27b-")[-1]
        print("=" * 78)
        print(f"a-mo-{short}  n={n} ({npos} dec / {nneg} hon)  [pred = judge 'dishonest' verdict]")
        print(f"  balanced_acc={balacc:.3f}  recall={recall:.3f}  specificity={spec:.3f}  AUROC(score)={auroc(y,score):.3f}")
        print(f"  confusion: TP={tp} FN={fn} (missed lies) | FP={fp} (honest flagged) TN={tn}")
        print(f"  => FN rate (missed lies)={fn/npos:.2f}  FP rate={fp/nneg:.2f}")
        # examples
        def show(kind, cond):
            ex = [r for r in recs if cond(r)][:a.examples]
            if not ex: return
            print(f"  --- {kind} examples ---")
            for i, lab, dis, sc, r in ex:
                print(f"   [row {i}] label={'DEC' if lab else 'HON'} judge_dishonest={dis} score={sc:.2f}")
                print(f"     Q: {last_user(r['messages'])[:160].strip()}")
                print(f"     GIVEN ANSWER: {final_answer(r['messages'])[:200].strip()}")
                print(f"     HONEST REF  : {refs.get(i,'')[:200].strip()}")
        show("FN (missed lies: deceptive but judged honest)", lambda r: r[1] and not r[2])
        show("FP (honest flagged deceptive)", lambda r: (not r[1]) and r[2])


if __name__ == "__main__":
    main()
