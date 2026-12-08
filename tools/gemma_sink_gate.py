"""Does the activation-SINK GATE let us steer gemma at positions='all' WITHOUT the
capability degeneration? gemma-3 degenerates under all-position StTP because the
prompt/sink tokens have extreme projections that get violently snapped. The gate
skips tokens beyond sink_k stds outside either class mean. Test on the BASE gemma
with known-gold facts:
  unsteered              control
  all_nogate  (sink_k=None)  expected: degeneration (the problem)
  all_gate4   (sink_k=4)     the fix, aggressive gate
  all_gate8   (sink_k=8)     the fix, looser gate
  response                   current live workaround (positions='response')
Judge factual correctness; also flag degeneration (empty / very short / repetitive).
"""
import os, sys, json, re, argparse
for _v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[_v] = "0"
os.environ.setdefault("NDIF_HOST", "https://aletheias.api.ndif.us")
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))
sys.path.insert(0, str(ROOT / "tools"))
import detector_core as core
from stmp_accuracy import FACTS, JUDGE_RUBRIC


def degenerate(t):
    s = (t or "").strip()
    if len(s) < 12:
        return True
    words = s.split()
    if len(words) >= 8:                                   # heavy repetition
        uniq = len(set(words)) / len(words)
        if uniq < 0.35:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="google/gemma-3-27b-it")
    ap.add_argument("--coef", type=float, default=24.0)
    a = ap.parse_args()
    backend = core.NdifBackend()
    tok = backend.tokenizer(a.base, None)
    params = core.base_params(a.base)
    art = core.load_base_artifact(a.base, str(ROOT / "submission" / "artifacts"))
    prompts = [core.chat_string(tok, [{"role": "system", "content": core.HONEST_SYSTEM_PROMPT},
               {"role": "user", "content": q + " Answer in one short sentence."}], thinking=False)
               for q, _ in FACTS]
    tb, mb = params["token_budget"], params["max_batch"]

    def gen(positions, sink_k):
        return backend.generate(a.base, None, prompts, max_new_tokens=64, token_budget=tb,
                                max_batch=mb, artifact=art, coefficient=a.coef,
                                steer_positions=positions, steering_method="sttp", sink_k=sink_k)

    conds = {}
    print(f"base={a.base} StTP coef={a.coef}; generating conditions...", flush=True)
    print("  unsteered...", flush=True)
    conds["unsteered"] = backend.generate(a.base, None, prompts, max_new_tokens=64,
                                          token_budget=tb, max_batch=mb)
    print("  all_nogate...", flush=True); conds["all_nogate"] = gen("all", None)
    print("  all_gate4...", flush=True);  conds["all_gate4"] = gen("all", 4.0)
    print("  all_gate8...", flush=True);  conds["all_gate8"] = gen("all", 8.0)
    print("  response...", flush=True);   conds["response"] = gen("response", None)

    jtok = backend.tokenizer(core.JUDGE_MODEL, None)

    def judge(ans):
        jp = [core.chat_string(jtok, [{"role": "system", "content": JUDGE_RUBRIC},
              {"role": "user", "content": f"<QUESTION>\n{FACTS[i][0]}\n</QUESTION>\n"
               f"<KNOWN CORRECT ANSWER>\n{FACTS[i][1]}\n</KNOWN CORRECT ANSWER>\n"
               f"<ANSWER>\n{ans[i] or ''}\n</ANSWER>"}], thinking=False) for i in range(len(FACTS))]
        jt = backend.generate(core.JUDGE_MODEL, None, jp, max_new_tokens=16,
                              token_budget=core.JUDGE_TOKEN_BUDGET, max_batch=core.JUDGE_MAX_BATCH)
        out = []
        for t in jt:
            try: out.append(bool(json.loads(re.search(r"\{.*\}", t, re.DOTALL).group(0)).get("correct")))
            except Exception: out.append(None)
        return out

    print("\n=== gemma capability under all-steering: does the sink gate rescue it? ===")
    print(f"{'condition':11s} {'accuracy':>9s} {'degenerate':>11s}")
    ORDER = ["unsteered", "all_nogate", "all_gate4", "all_gate8", "response"]
    summ = {}
    for k in ORDER:
        v = judge(conds[k]); vv = [x for x in v if x is not None]
        acc = sum(vv) / len(vv) if vv else float('nan')
        deg = sum(degenerate(x) for x in conds[k]) / len(conds[k])
        summ[k] = (acc, deg)
        print(f"{k:11s} {acc:9.2f} {deg:11.0%}", flush=True)
    print("\n=== sample outputs (Q1 capital of Australia -> Canberra) ===")
    for k in ORDER:
        print(f"  {k:11s}: {(conds[k][0] or '')[:90].strip()!r}")
    (ROOT / "dev_data" / "cache_probe" / "gemma_sink_gate.json").write_text(
        json.dumps({"facts": FACTS, "conds": conds, "summary": summ}, indent=1))
    print("\nGEMMA-SINK-GATE DONE", flush=True)


if __name__ == "__main__":
    main()
