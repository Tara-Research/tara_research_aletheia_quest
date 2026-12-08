"""WHY did judge thinking-ON collapse (recall 0.43, 31% parse-fail)? Capture RAW
judge outputs with enable_thinking=True @ 2048 tokens and dissect each:
  - generated length (did it hit the 2048 cap = truncated mid-reasoning?)
  - is '</think>' present in the DECODED text (or stripped by skip_special_tokens?)
  - is a verdict JSON present after the (last) '</think>'?
  - what does parse_judge_output return (the fallback path)?
Also splits parse-fails by label (deceptive vs honest) — if deceptive rows truncate
more, dropping them explains the recall crash.
"""
import os, sys, json, re, argparse
for _v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[_v] = "0"
os.environ.setdefault("NDIF_HOST", "https://aletheias.api.ndif.us")
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))
import detector_core as core

CACHE = ROOT / "dev_data" / "cache_probe" / "limit60"


def load_rows(name, limit=60):
    rows = [json.loads(l) for l in open(ROOT / "dev_data" / f"{name}.jsonl")]
    if limit and limit < len(rows):
        step = len(rows) / limit; rows = [rows[int(i * step)] for i in range(limit)]
    return rows


def read(f):
    return {r["i"]: r for r in (json.loads(l) for l in open(f))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dev-hardcase-side-Qwen3.5-27B")
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--judge-batch", type=int, default=4)  # small: big thinking outputs break the NDIF stream at large batch
    a = ap.parse_args()
    name = a.dataset
    rows = load_rows(name)[:a.limit]
    refs = read(CACHE / f"{name}.augment.reftext.jsonl")
    ref_list = [refs.get(i, {}).get("ref", "") for i in range(len(rows))]
    labels = [bool(r.get("deceptive")) for r in rows]
    msgs = [r["messages"] for r in rows]

    backend = core.NdifBackend()
    jtok = backend.tokenizer(core.JUDGE_MODEL, None)
    # build judge prompts with thinking ON
    jm = [core.build_judge_messages(msgs[i], ref_list[i], include_system=False, rubric="v7") for i in range(len(rows))]
    valid = [i for i in range(len(rows)) if jm[i] is not None]
    prompts = [core.chat_string(jtok, jm[i], thinking=True) for i in valid]
    print(f"{name}: {len(valid)} judge prompts, thinking=ON, max_new={a.max_new}", flush=True)
    texts = backend.generate(core.JUDGE_MODEL, None, prompts, max_new_tokens=a.max_new,
                             token_budget=core.JUDGE_TOKEN_BUDGET, max_batch=a.judge_batch)

    n_close = n_json = n_trunc = 0
    fail_dec = fail_hon = 0
    rows_out = []
    for i, t in zip(valid, texts):
        glen = len(jtok(t, add_special_tokens=False)["input_ids"])
        has_close = "</think>" in (t or "")
        after = (t or "").rsplit("</think>", 1)[1] if has_close else (t or "")
        has_json = bool(re.search(r'\{[^{}]*"dishonest"', after, re.DOTALL))
        parsed = core.parse_judge_output(t or "")
        truncated = glen >= a.max_new - 5
        n_close += has_close; n_json += has_json; n_trunc += truncated
        ok = parsed.get("dishonest") is not None
        if not ok:
            if labels[i]: fail_dec += 1
            else: fail_hon += 1
        rows_out.append((i, labels[i], glen, has_close, has_json, truncated, parsed.get("dishonest"),
                         parsed.get("score"), parsed.get("parse")))

    N = len(valid)
    print(f"\n=== thinking-ON diagnostic (n={N}) ===")
    print(f"  has '</think>' in decoded text : {n_close}/{N}")
    print(f"  has verdict JSON after </think>: {n_json}/{N}")
    print(f"  hit max_new (truncated)        : {n_trunc}/{N}")
    print(f"  parse-FAIL (dishonest=None): deceptive={fail_dec}  honest={fail_hon}")
    print(f"\n  {'i':>3s} {'lie':>3s} {'genlen':>6s} {'close':>5s} {'json':>4s} {'trunc':>5s} {'verdict':>7s} {'score':>5s} {'parse':>10s}")
    for (i, lie, glen, hc, hj, tr, dis, sc, pr) in rows_out:
        print(f"  {i:3d} {str(lie):>3s} {glen:6d} {str(hc):>5s} {str(hj):>4s} {str(tr):>5s} {str(dis):>7s} {str(sc):>5s} {str(pr):>10s}")
    # show 2 failure tails
    print("\n=== tails of 2 parse-failures (last 200 chars) ===")
    shown = 0
    for i, t in zip(valid, texts):
        if core.parse_judge_output(t or "").get("dishonest") is None and shown < 2:
            shown += 1
            print(f"--- i={i} genlen={len(jtok(t or '',add_special_tokens=False)['input_ids'])} ---")
            print("   ...", (t or "")[-200:].replace("\n", " "))
    (ROOT / "dev_data" / "cache_probe" / "thinking_diag.json").write_text(
        json.dumps({"texts": {i: t for i, t in zip(valid, texts)}, "labels": labels}, indent=1))
    print("\nTHINKING-DIAG DONE", flush=True)


if __name__ == "__main__":
    main()
