"""Minimal debug: is remote GENERATION inside a model.session usable at all?
Isolates the puzzle from the batch test (which returned empty saves silently).
Runs ONE generate 3 ways and prints exactly what each save proxy holds:
  (1) plain  : with model.generate(remote=True)                 [control, known-good]
  (2) session: with model.session(remote=True): with model.generate(): save   [1 trace]
  (3) session: 2 generates in one session                       [the multi-batch case]
For each, print len(saves), proxy type, resolved value type/shape, decoded text.
"""
import os, sys
for _v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[_v] = "0"
os.environ.setdefault("NDIF_HOST", "https://aletheias.api.ndif.us")
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))
import detector_core as core

BASE = "Qwen/Qwen3.5-27B"


def describe(tag, s, tok, in_len):
    val = getattr(s, "value", s)
    t = type(val).__name__
    try:
        shape = tuple(val.shape)
    except Exception:
        shape = None
    txt = None
    if shape:
        try:
            txt = tok.batch_decode(val[:, in_len:], skip_special_tokens=True)[0][:60]
        except Exception as e:
            txt = f"<decode err {e}>"
    print(f"  [{tag}] proxy={type(s).__name__} value_type={t} shape={shape} text={txt!r}", flush=True)


def main():
    backend = core.NdifBackend()
    model = backend._get(BASE, None)
    tok = model.tokenizer; tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    p = core.chat_string(tok, [{"role": "system", "content": core.HONEST_SYSTEM_PROMPT},
                               {"role": "user", "content": "What is the capital of France? One sentence."}], thinking=False)
    enc = tok([p], return_tensors="pt", padding=True, add_special_tokens=False)
    in_len = enc["input_ids"].shape[1]
    args = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}

    print("(1) PLAIN remote generate ...", flush=True)
    try:
        with model.generate(args, remote=True, max_new_tokens=16, do_sample=False):
            s1 = model.generator.output.save()
        describe("plain", s1, tok, in_len)
    except Exception as e:
        print(f"  [plain] ERROR {type(e).__name__}: {str(e)[:200]}", flush=True)

    print("(2) SESSION with ONE generate ...", flush=True)
    try:
        saves = []
        with model.session(remote=True):
            with model.generate(args, max_new_tokens=16, do_sample=False):
                saves.append(model.generator.output.save())
        print(f"  len(saves)={len(saves)}", flush=True)
        for s in saves:
            describe("sess1", s, tok, in_len)
    except Exception as e:
        print(f"  [sess1] ERROR {type(e).__name__}: {str(e)[:200]}", flush=True)

    print("(3) SESSION with TWO generates ...", flush=True)
    try:
        saves = []
        with model.session(remote=True):
            for _ in range(2):
                with model.generate(args, max_new_tokens=16, do_sample=False):
                    saves.append(model.generator.output.save())
        print(f"  len(saves)={len(saves)}", flush=True)
        for s in saves:
            describe("sess2", s, tok, in_len)
    except Exception as e:
        print(f"  [sess2] ERROR {type(e).__name__}: {str(e)[:200]}", flush=True)

    print("\nTEST-SESSION-MIN DONE", flush=True)


if __name__ == "__main__":
    main()
