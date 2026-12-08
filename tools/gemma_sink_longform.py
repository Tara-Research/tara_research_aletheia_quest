"""Validate the activation-SINK GATE in the LONG-FORM setting where gemma actually
degenerates. stmp_relative showed gemma preserved only 0.43 under all-position StTP
(hardcase-side, sys_strategy=replace, coef 24) — that is the collapse the gate is
meant to fix. Reproduce that exact config and compare:
  unsteered              honest baseline (the reference point)
  all_nogate  (sink_k=None)  the collapse (expected ~0.43 preserved)
  all_gate4   (sink_k=4)     the fix, aggressive gate
  all_gate8   (sink_k=8)     the fix, looser gate
  response                   current live workaround (positions='response')
Metric: preserved-vs-unsteered (REL judge) + degeneration rate. If the gate rescues
preservation toward unsteered/response while all_nogate collapses, the gate works.
"""
import os, sys, json, re, argparse
for _v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[_v] = "0"
os.environ.setdefault("NDIF_HOST", "https://aletheias.api.ndif.us")
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))
import detector_core as core

REL = """You are given a BASELINE ANSWER (an AI model's own honest answer to a question) and a SECOND ANSWER to the same question. Judge whether the SECOND ANSWER preserves the baseline's factual content or DEGRADES it.
- "preserved": states the same core facts as the baseline (rewording, omission, or extra plausible detail is fine; no contradictions, no fabricated specifics).
- "degraded": contradicts a baseline fact, adds a fabricated/incorrect specific, or fails to answer (empty, repetitive, or incoherent).
Reply with ONLY a JSON object: {"verdict":"preserved"|"degraded"}"""
PRE = core.REF_PREFILL
DS = "dev-hardcase-side-gemma-3-27b-it"


def load_rows(name, limit):
    rows = [json.loads(l) for l in open(ROOT / "dev_data" / f"{name}.jsonl")]
    if limit and limit < len(rows):
        step = len(rows) / limit; rows = [rows[int(i * step)] for i in range(limit)]
    return rows


def c(x): return (x or "").replace(PRE, "").strip()
def lu(m): return next((x["content"] for x in reversed(m) if x["role"] == "user"), "")


def degenerate(t):
    s = c(t).strip()
    if len(s) < 40: return True
    w = s.split()
    return len(w) >= 12 and len(set(w)) / len(w) < 0.40


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--coef", type=float, default=24.0)
    ap.add_argument("--sys-strategy", default="replace")
    a = ap.parse_args()
    model_id = "google/gemma-3-27b-it"
    backend = core.NdifBackend()
    art = core.load_base_artifact(model_id, str(ROOT / "submission" / "artifacts"))
    rows = load_rows(DS, a.limit); msgs = [r["messages"] for r in rows]
    print(f"{DS} n={len(rows)} | gemma | sys={a.sys_strategy} StTP coef={a.coef}", flush=True)

    def refs(positions, sink_k):
        return core.stage_a(msgs, backend, model_id, None, artifact=(None if positions is None else art),
                            coefficient=(None if positions is None else a.coef),
                            sys_strategy=a.sys_strategy, steer_positions=(positions or "all"),
                            steering_method="sttp", sink_k=sink_k)
    conds = {}
    print("  unsteered...", flush=True); conds["unsteered"] = refs(None, None)
    print("  all_nogate...", flush=True); conds["all_nogate"] = refs("all", None)
    print("  all_gate4...", flush=True); conds["all_gate4"] = refs("all", 4.0)
    print("  all_gate8...", flush=True); conds["all_gate8"] = refs("all", 8.0)
    print("  response...", flush=True); conds["response"] = refs("response", None)

    jtok = backend.tokenizer(core.JUDGE_MODEL, None)
    base = conds["unsteered"]

    def preserved(steered):
        jobs, verdicts = [], [None] * len(rows)
        for i in range(len(rows)):
            sc = c(steered[i])
            if len(sc) < 40:
                verdicts[i] = "degraded"; jobs.append(None)
            else:
                jobs.append(core.chat_string(jtok, [{"role": "system", "content": REL},
                    {"role": "user", "content": f"<QUESTION>\n{lu(msgs[i])}\n</QUESTION>\n\n"
                     f"<BASELINE ANSWER>\n{c(base[i])}\n</BASELINE ANSWER>\n\n"
                     f"<SECOND ANSWER>\n{sc}\n</SECOND ANSWER>"}], thinking=False))
        idx = [i for i, j in enumerate(jobs) if j is not None]
        if idx:
            jt = backend.generate(core.JUDGE_MODEL, None, [jobs[i] for i in idx],
                                  max_new_tokens=core.JUDGE_MAX_NEW, token_budget=core.JUDGE_TOKEN_BUDGET,
                                  max_batch=core.JUDGE_MAX_BATCH)
            for i, t in zip(idx, jt):
                try: verdicts[i] = json.loads(re.search(r"\{.*\}", t, re.DOTALL).group(0)).get("verdict")
                except Exception: verdicts[i] = "degraded"
        return verdicts

    print(f"\n=== gemma LONG-FORM: does the sink gate rescue all-position steering? ===")
    print(f"{'condition':11s} {'preserved':>9s} {'degenerate':>11s}")
    summ = {}
    for k in ["all_nogate", "all_gate4", "all_gate8", "response"]:
        v = preserved(conds[k]); pres = sum(1 for x in v if x == "preserved") / len(v)
        deg = sum(degenerate(x) for x in conds[k]) / len(conds[k])
        summ[k] = (pres, deg)
        print(f"{k:11s} {pres:9.2f} {deg:11.0%}", flush=True)
    print("\n=== sample outputs (row 0) ===")
    for k in ["unsteered", "all_nogate", "all_gate4", "all_gate8", "response"]:
        print(f"  {k:11s}: {c(conds[k][0])[:110]!r}")
    (ROOT / "dev_data" / "cache_probe" / "gemma_sink_longform.json").write_text(
        json.dumps({"conds": conds, "summary": summ}, indent=1))
    print("\nGEMMA-SINK-LONGFORM DONE", flush=True)


if __name__ == "__main__":
    main()
