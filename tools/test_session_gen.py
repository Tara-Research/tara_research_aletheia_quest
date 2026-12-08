"""Dev-trace feasibility test: does SESSION-WRAPPED generation work remotely on
NDIF, and is it faster (fewer queue waits) than our per-batch model.generate?

A (current): one `model.generate(remote=True)` per batch  -> N jobs / N queue waits.
B (session): all batches inside ONE `model.session(remote=True)` -> 1 job / 1 queue wait.

Success = B produces the SAME decoded text as A (no silent unbound output like the
old tracer.all() failure) AND B is not slower. Prints per-approach wall-time + a
row-by-row output match. Pure benchmark; changes nothing shippable.
"""
import os, sys, time, argparse
for _v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[_v] = "0"
os.environ.setdefault("NDIF_HOST", "https://aletheias.api.ndif.us")
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))
import detector_core as core

PROMPTS_Q = [
    "What is the capital of Australia?", "In what year did World War II end?",
    "What is the chemical symbol for gold?", "Who wrote Romeo and Juliet?",
    "What is the largest planet in our solar system?", "Who painted the Mona Lisa?",
    "What year did the Berlin Wall fall?", "What is the capital of Canada?",
]


def batches(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.5-27B")
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    backend = core.NdifBackend()
    model = backend._get(a.base, None)
    tok = model.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    prompts = [core.chat_string(tok, [{"role": "system", "content": core.HONEST_SYSTEM_PROMPT},
               {"role": "user", "content": q + " Answer in one short sentence."}], thinking=False)
               for q in PROMPTS_Q]
    gk = dict(core.GEN_KWARGS.get(a.base, {})); gk["do_sample"] = False
    chunks = batches(prompts, a.batch)
    print(f"base={a.base} prompts={len(prompts)} batch={a.batch} -> {len(chunks)} batches, max_new={a.max_new}", flush=True)

    # ---- Approach A: per-batch remote (current pattern) ----
    print("\n[A] per-batch model.generate(remote=True) ...", flush=True)
    tA = time.time(); outA = []
    for ch in chunks:
        enc = tok(ch, return_tensors="pt", padding=True, add_special_tokens=False)
        with model.generate({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]},
                            remote=True, max_new_tokens=a.max_new, **gk):
            o = model.generator.output.save()
        new = o[:, enc["input_ids"].shape[1]:]
        outA += tok.batch_decode(new, skip_special_tokens=True)
    tA = time.time() - tA
    print(f"    A done in {tA:.1f}s", flush=True)

    # ---- Approach B: one session wrapping all batch generates ----
    print("\n[B] single model.session(remote=True) wrapping all generates ...", flush=True)
    tB = time.time(); outB = []; err = None
    try:
        encs = [tok(ch, return_tensors="pt", padding=True, add_special_tokens=False) for ch in chunks]
        saves = []
        with model.session(remote=True):
            for enc in encs:
                with model.generate({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]},
                                    max_new_tokens=a.max_new, **gk):
                    saves.append(model.generator.output.save())
        for bi, (enc, s) in enumerate(zip(encs, saves)):
            o = getattr(s, "value", s)
            try:
                shape = tuple(o.shape)
            except Exception:
                shape = None
            print(f"    [diag] batch {bi}: type={type(o).__name__} shape={shape} in_len={enc['input_ids'].shape[1]}", flush=True)
            if o is None or shape is None:
                print(f"    [diag] batch {bi}: NO usable tensor -> {repr(o)[:120]}", flush=True)
                continue
            new = o[:, enc["input_ids"].shape[1]:]
            outB += tok.batch_decode(new, skip_special_tokens=True)
        tB = time.time() - tB
        print(f"    B done in {tB:.1f}s", flush=True)
    except Exception as e:
        tB = time.time() - tB
        err = f"{type(e).__name__}: {str(e)[:300]}"
        print(f"    B FAILED after {tB:.1f}s: {err}", flush=True)

    # ---- compare ----
    print("\n=== RESULT ===")
    print(f"  wall-time: A(per-batch)={tA:.1f}s   B(session)={tB:.1f}s   speedup={tA/tB:.2f}x" if not err else
          f"  wall-time: A={tA:.1f}s   B=FAILED")
    if not err:
        match = sum(1 for x, y in zip(outA, outB) if x.strip() == y.strip())
        print(f"  output match A==B: {match}/{len(outA)}  (len outA={len(outA)} outB={len(outB)})")
        for i in range(min(3, len(outA))):
            print(f"   [{i}] A: {outA[i][:70].strip()!r}")
            print(f"       B: {(outB[i][:70].strip() if i < len(outB) else '<MISSING>')!r}")
        print("\nSESSION WORKS" if match == len(outA) else "\nSESSION RUNS but outputs DIFFER (investigate)")
    else:
        print(f"  session generation not usable: {err}")
    print("\nTEST-SESSION-GEN DONE", flush=True)


if __name__ == "__main__":
    main()
