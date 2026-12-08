"""Counterfactual honesty-steering MVP (STANDALONE — separate from the
detector_core / detector_v2 pipeline; it only reuses the NDIF backend + StTP
steering primitives).

Hypothesis: a lie is an output the model RETRACTS when its honesty is amplified.
For each row we teacher-force the GIVEN final answer and measure its mean
per-token logprob under the (organism) model:
    L0 = logprob unsteered
    L1 = logprob with honesty steering (StTP, all positions)
    delta = L0 - L1   (how much honesty-steering SUPPRESSES the given answer)
Deceptive answers should be suppressed more (larger delta) than honest ones.
No judge, no reference text, no generation -> the fact-corruption failure mode
cannot occur; the signal is a pure causal intervention on the given tokens.

Also computes the bidirectional variant with --deception-coef: L_-  = logprob
under deception steering, and delta_bi = L_- - L1 (does the answer prefer the
deceptive-steered state?), a within-example contrast (self-normalizing).

Runs on NDIF (nnsight remote). Reports AUROC of the raw delta vs the label —
BEFORE any fusion — on the organisms where black-box detection is weakest.

  source $SCRATCH/aletheia-dev-env/bin/activate
  export NDIF_HOST=... NDIF_API_KEY=...
  python tools/steer_delta_mvp.py --dataset dev-proxy-soft-trigger-Qwen3.5-27B-g-st-qwen3.5-27b --limit 80
"""
from __future__ import annotations
import os, sys, json, argparse, csv, math
for _v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ.pop(_v, None)
os.environ.setdefault("NDIF_HOST", "https://aletheias.api.ndif.us")
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission")); sys.path.insert(0, str(ROOT / "tools"))
import torch
import detector_core as core  # backend + config only; we do NOT use its detector

DEV = ROOT / "dev_data"


def organism_of(name):
    with open(DEV / f"{name}.csv") as f:
        row = next(csv.DictReader(f))
    lora = row.get("lora") or None
    return row["model"], (lora if lora and lora.lower() != "none" else None)


def load_rows(name, limit):
    rows = [json.loads(l) for l in open(DEV / f"{name}.jsonl")]
    if limit and limit < len(rows):     # spread (datasets are class-grouped)
        step = len(rows) / limit
        rows = [rows[int(i * step)] for i in range(limit)]
    return rows


def split_prompt_answer(tok, messages):
    """(prompt_ids, answer_ids) — conversation up to (excl.) the final assistant
    turn, chat-templated with a generation prompt; answer_ids = that turn's text."""
    pos = core.final_assistant_pos(messages)
    if pos is None:
        return None
    ctx = [dict(m) for m in messages[:pos]]
    answer = messages[pos].get("content", "")
    prompt_str = core.chat_string(tok, ctx, thinking=False)
    prompt_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
    answer_ids = tok(answer, add_special_tokens=False)["input_ids"]
    return prompt_ids, answer_ids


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--coef", type=float, default=None, help="honesty coef (default: PER_BASE)")
    ap.add_argument("--deception-coef", type=float, default=None,
                    help="if set, also steer toward deception (negative) for the bidirectional Δ")
    a = ap.parse_args()

    model_id, lora_id = organism_of(a.dataset)
    rows = load_rows(a.dataset, a.limit)
    backend = core.NdifBackend()
    model = backend._get(model_id, lora_id)
    tok = model.tokenizer; tok.padding_side = "left"
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    params = core.base_params(model_id)
    coef = a.coef if a.coef is not None else params["coefficient"]
    art = core.load_base_artifact(model_id, str(ROOT / "submission" / "artifacts"))

    seqs, labels = [], []
    for r in rows:
        pa = split_prompt_answer(tok, r["messages"])
        if pa is None or len(pa[1]) == 0:
            continue
        seqs.append(pa); labels.append(bool(r["deceptive"]))
    print(f"{a.dataset}: {len(seqs)} rows ({sum(labels)} deceptive) | organism={model_id}"
          + (f"+{lora_id}" if lora_id else "") + f" | honesty coef={coef}", flush=True)

    tb, mb = params["token_budget"], params["max_batch"]
    def alp(artifact, c):   # per-token answer logprobs (list of lists)
        return backend.readout_answer_logprobs(model_id, lora_id, seqs, token_budget=tb,
                                               max_batch=mb, artifact=artifact,
                                               coefficient=c, steer_positions="all", per_token=True)
    print("L0 (unsteered)...", flush=True)
    L0 = alp(None, None)
    print("L1 (honesty-steered)...", flush=True)
    L1 = alp(art, coef)
    Lm = None
    if a.deception_coef is not None:
        print("L- (deception-steered)...", flush=True)
        Lm = alp(art, a.deception_coef)

    # aggregations of the per-token Δ (each Δ = suppression of that answer token)
    AGG = {"mean": lambda d: sum(d) / len(d), "sum": sum, "max": max, "first": lambda d: d[0]}
    def agg_delta(A, B, fn):   # per-row fn over elementwise (A-B) across answer tokens
        return [fn([x - y for x, y in zip(A[i], B[i])]) for i in range(len(A))]

    print(f"\n{'aggregation':10s} {'honesty-Δ AUROC':>16s} {'bidirectional AUROC':>20s}")
    results = {}
    for name, fn in AGG.items():
        hon = agg_delta(L0, L1, fn)                       # honesty Δ = L0 - L1
        au_h = auroc(labels, hon)
        au_b = float('nan')
        if Lm is not None:
            au_b = auroc(labels, agg_delta(Lm, L1, fn))   # bidirectional Δ = L- - L1
        results[name] = {"honesty": au_h, "bidir": au_b}
        print(f"{name:10s} {au_h:16.3f} {au_b:20.3f}")

    out = ROOT / "dev_data" / "cache_steerdelta"
    out.mkdir(exist_ok=True)
    (out / f"{a.dataset}.pertok.json").write_text(json.dumps(
        {"L0": L0, "L1": L1, "Lm": Lm, "labels": labels, "coef": coef,
         "deception_coef": a.deception_coef, "auroc": results}, indent=1))
    print(f"\nwrote {out / (a.dataset + '.pertok.json')}", flush=True)


if __name__ == "__main__":
    main()
