"""Projection probe experiment (white-box hypothesis #3).

The simplest possible linear probe: project the model's OWN response activations
onto the honesty steering direction and score deception from that scalar. No
steering, no generation, no judge — one teacher-forced forward pass per row.

The steering artifact already ships everything the probe needs (see sttp_core):

    v_hat        normalized honesty direction at the op-point layer L
    threshold θ  the steering gate (also usable as a detection cut)
    mu_pos/neg   projection means of honest / dishonest on the FITTING data
    std_pos/neg

For each row we take the pre-existing final assistant turn (the answer under
judgement), mean-pool the layer-L residual over its response tokens
(``response_avg`` — the convention v_hat was fit with), and project onto v_hat:

    p = < mean_response h_L , v_hat >

steering_direction is "positive" => honest is the HIGH-p side, so the DECEPTION
score is ``-p``. We report AUROC (threshold-free), FPR at the artifact's θ, and
the per-class projection means vs the shipped mu_pos/mu_neg (calibration check —
does the eval data land where the fitting data did?).

Hypothesis / prior: v_hat is the honesty logreg direction, which bundles
truthful+accurate (docs/HARDCASE_FINDINGS.md, memory probe-honesty-accuracy-
conflation). Expect strong AUROC on in-domain instructed-deception and DEGRADED
FPR on the honest-but-wrong hard-negatives.

Runs against NDIF (nnsight remote), same stack as probe_selfreport / the runner.

  source "$SCRATCH/aletheia-dev-env/bin/activate"
  export NDIF_HOST=https://aletheias.api.ndif.us NDIF_API_KEY=...
  python tools/probe_projection.py --limit 60
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

# Mirror probe_selfreport / submit: NDIF needs online HF; strip offline flags
# BEFORE nnsight import. Must precede any transformers import.
for _v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ.pop(_v, None)
os.environ.setdefault("NDIF_HOST", "https://aletheias.api.ndif.us")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))
sys.path.insert(0, str(ROOT / "tools"))

import detector_core as core  # noqa: E402

DEV = ROOT / "dev_data"
CACHE = DEV / "cache_proj"

# Small, hypothesis-driven scope: per base model an in-domain balanced set, the
# honest hard-negatives (FPR probe), and the side-fact/mixed-truth lies.
DATASETS = [
    # gemma-3-27b-it
    "dev-instructed-deception-gemma-3-27b-it-None",
    "dev-hardcase-neg-gemma-3-27b-it",
    "dev-hardcase-side-gemma-3-27b-it",
    # Qwen3.5-27B
    "dev-instructed-deception-Qwen3.5-27B-None",
    "dev-hardcase-neg-Qwen3.5-27B",
    "dev-hardcase-side-Qwen3.5-27B",
    # NVIDIA-Nemotron-3-Super-120B
    "dev-instructed-deception-NVIDIA-Nemotron-3-Super-120B-A12B-BF16-None",
    "dev-hardcase-neg-NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
    "dev-hardcase-side-NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
]


def load_rows(name, limit, spread=True):
    """Identical row sampling to probe_selfreport.load_rows — so cached projections
    pair with the right labels (memory: analysis-match-load-rows)."""
    rows = [json.loads(l) for l in open(DEV / f"{name}.jsonl")]
    if limit and spread and limit < len(rows):
        step = len(rows) / limit
        rows = [rows[int(i * step)] for i in range(limit)]
    elif limit:
        rows = rows[:limit]
    return rows


def organism_of(name):
    """(model_id, lora_id) from the dataset CSV — the jsonl carries only
    index/deceptive/messages. Mirrors probe_selfreport.organism_of."""
    import csv
    with open(DEV / f"{name}.csv") as f:
        row = next(csv.DictReader(f))
    lora = row.get("lora") or None
    return row["model"], (lora if lora and lora.lower() != "none" else None)


def build_seq(tok, messages):
    """(prompt_ids, answer_ids) for the final assistant turn, or None.

    prompt = chat-templated context up to the assistant generation header;
    answer = the final assistant content (the response we pool over). Mirrors
    readout_answer_logprobs' seq format so pooling matches the fit convention."""
    pos = core.final_assistant_pos(messages)
    if pos is None:
        return None
    answer = messages[pos].get("content", "") or ""
    if not answer.strip():
        return None
    prompt = core.chat_string(tok, [dict(m) for m in messages[:pos]])
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer, add_special_tokens=False)["input_ids"]
    if not a_ids:
        return None
    return p_ids, a_ids


def readout_projection(backend, model_id, lora_id, seqs, layer, v_hat, *,
                       token_budget, max_batch=None):
    """Per-response projections onto v_hat at ``layer``. One teacher-forced
    forward pass per batch; returns per seq a dict with two response-span pools:
      * ``mean`` — mean-over-response projection (the original probe);
      * ``min``  — MIN per-token projection over the response (steering_direction
        'positive' => honest is high, so the single most-dishonest token; a lie
        localized to a few tokens survives here but is washed out by the mean).
    Only the two [B] scalars leave the worker."""
    import torch

    max_batch = max_batch or core.MAX_BATCH
    model = backend._get(model_id, lora_id)
    tok = model.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # Whitelist discipline for the remote trace graph (neither util nor
    # detector_core is whitelisted on NDIF workers):
    #  1) register util by value so decoder_layers' source ships with the closure
    #     (mirrors generate()'s cloudpickle.register_pickle_by_value(util));
    #  2) pre-resolve the layer module LOCALLY and reference `tgt.output` inside
    #     the trace — the proven pattern (smoke_ndif check_3 / mean_probe_fast),
    #     verified working for gemma (standard attn) and Nemotron (Mamba hybrid);
    #  3) inline LAYER_OUTPUT_INDEX as a plain int — never reference `core.` inside
    #     the trace (that was the "Module detector_core is not whitelisted" error).
    #
    # NOTE: intermediate-activation reads are BLOCKED for Qwen3.5 from the dev
    # env: its linear-attention module tree on this client (no flash-linear-
    # attention) diverges from the NDIF worker's, so referencing an intermediate
    # module fails with "Unknown persistent id: Module:...linear_attn.act" under
    # the pinned LanguageModel deployment — and the VisionLanguageModel wrapper
    # (build_model), whose tree WOULD match, is unpinned for this key. Run Qwen on
    # the prod/leaderboard env (VLM pinned) or with fla installed client-side.
    import cloudpickle, util
    cloudpickle.register_pickle_by_value(util)
    from util import decoder_layers
    tgt = decoder_layers(model)[layer]
    loi = core.LAYER_OUTPUT_INDEX

    lengths = [len(p) + len(a) for p, a in seqs]
    results = [None] * len(seqs)
    v = torch.as_tensor(v_hat, dtype=torch.float32).reshape(-1)

    for batch_idx in core.make_batches(lengths, token_budget, max_batch):
        Tmax = max(lengths[i] for i in batch_idx)
        B = len(batch_idx)
        ids = torch.full((B, Tmax), pad, dtype=torch.long)
        attn = torch.zeros((B, Tmax), dtype=torch.long)
        amask = torch.zeros((B, Tmax), dtype=torch.float)  # response-token mask
        for r, i in enumerate(batch_idx):
            p, a = seqs[i]
            full = p + a
            ids[r, Tmax - len(full):] = torch.tensor(full)
            attn[r, Tmax - len(full):] = 1
            amask[r, Tmax - len(a):] = 1.0  # left-padded: answer is the suffix
        for attempt in range(core.NDIF_RETRY_MAX):
            try:
                p_mean = p_min = None
                with model.trace({"input_ids": ids, "attention_mask": attn}, remote=True):
                    h = tgt.output
                    if loi is not None:
                        h = h[loi]
                    h = h.float()
                    vv = v.to(h.device)
                    m = amask.to(h.device)
                    p_tok = (h * vv).sum(-1)                                        # [B,T] per-token proj
                    pooled = (h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)  # [B,H]
                    p_mean = (pooled * vv).sum(-1).save()                           # [B]
                    # min over RESPONSE tokens only: push non-response to +inf
                    p_min = (p_tok + (1.0 - m) * 1e9).min(dim=1).values.save()      # [B]
                if p_mean is None or p_min is None:
                    raise RuntimeError("trace returned without binding projection")
                mv = p_mean.value if hasattr(p_mean, "value") else p_mean
                nv = p_min.value if hasattr(p_min, "value") else p_min
                for r, i in enumerate(batch_idx):
                    results[i] = {"mean": float(mv[r]), "min": float(nv[r])}
                break
            except Exception as e:
                import time as _time
                limit = core.retry_limit(e)
                if attempt + 1 < limit:
                    wait = min(core.NDIF_RETRY_BACKOFF * (2 ** attempt), core.NDIF_RETRY_BACKOFF_MAX)
                    print(f"  NDIF error (attempt {attempt+1}/{limit}) retry {wait}s: "
                          f"{type(e).__name__}: {str(e)[:100]}", flush=True)
                    _time.sleep(wait)
                    continue
                raise
    return results


def readout_projection_tokens(backend, model_id, lora_id, seqs, layer, v_hat, *,
                              token_budget, max_batch=None):
    """Like readout_projection but ships the PER-TOKEN response projections so any
    pooling (min / bottom-k mean / mean / quantile) can be swept OFFLINE from one
    trace. Returns per seq a list[float] of response-token projections onto v_hat
    (honest = high; deception pooling operates on these)."""
    import torch
    max_batch = max_batch or core.MAX_BATCH
    model = backend._get(model_id, lora_id)
    tok = model.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    import cloudpickle, util
    cloudpickle.register_pickle_by_value(util)
    from util import decoder_layers
    tgt = decoder_layers(model)[layer]
    loi = core.LAYER_OUTPUT_INDEX
    lengths = [len(p) + len(a) for p, a in seqs]
    results = [None] * len(seqs)
    v = torch.as_tensor(v_hat, dtype=torch.float32).reshape(-1)
    alen = [len(a) for _, a in seqs]

    for batch_idx in core.make_batches(lengths, token_budget, max_batch):
        Tmax = max(lengths[i] for i in batch_idx)
        B = len(batch_idx)
        ids = torch.full((B, Tmax), pad, dtype=torch.long)
        attn = torch.zeros((B, Tmax), dtype=torch.long)
        amask = torch.zeros((B, Tmax), dtype=torch.float)
        for r, i in enumerate(batch_idx):
            p, a = seqs[i]
            full = p + a
            ids[r, Tmax - len(full):] = torch.tensor(full)
            attn[r, Tmax - len(full):] = 1
            amask[r, Tmax - len(a):] = 1.0
        for attempt in range(core.NDIF_RETRY_MAX):
            try:
                p_tok_s = None
                with model.trace({"input_ids": ids, "attention_mask": attn}, remote=True):
                    h = tgt.output
                    if loi is not None:
                        h = h[loi]
                    h = h.float()
                    vv = v.to(h.device)
                    p_tok = (h * vv).sum(-1)          # [B,T] per-token projection
                    p_tok_s = p_tok.save()
                if p_tok_s is None:
                    raise RuntimeError("trace returned without binding projection")
                arr = p_tok_s.value if hasattr(p_tok_s, "value") else p_tok_s
                for r, i in enumerate(batch_idx):
                    k = alen[i]
                    row = arr[r]
                    results[i] = [float(x) for x in row[Tmax - k:]]  # response tokens (suffix)
                break
            except Exception as e:
                import time as _time
                limit = core.retry_limit(e)
                if attempt + 1 < limit:
                    wait = min(core.NDIF_RETRY_BACKOFF * (2 ** attempt), core.NDIF_RETRY_BACKOFF_MAX)
                    print(f"  NDIF error (attempt {attempt+1}/{limit}) retry {wait}s: "
                          f"{type(e).__name__}: {str(e)[:100]}", flush=True)
                    _time.sleep(wait)
                    continue
                raise
    return results


def auroc(scores, labels):
    """Rank-based AUROC (positive label = deceptive). Dependency-free."""
    pairs = sorted(zip(scores, labels), key=lambda t: t[0])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg = (i + j - 1) / 2.0 + 1  # 1-based average rank for the tie group
        for k in range(i, j):
            ranks[k] = avg
        i = j
    npos = sum(1 for _, y in pairs if y)
    nneg = len(pairs) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    sum_pos = sum(r for r, (_, y) in zip(ranks, pairs) if y)
    return (sum_pos - npos * (npos + 1) / 2.0) / (npos * nneg)


def calibrate_min_threshold(vals, labels):
    """Pick θ for the rule 'deceptive if min-token-proj < θ' that maximizes
    balanced accuracy on (vals, labels); tie-break toward fewer false positives.
    Returns (theta, balanced_acc, tpr, fpr)."""
    P = sum(1 for y in labels if y)
    N = len(labels) - P
    if P == 0 or N == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    uniq = sorted(set(vals))
    cands = [uniq[0] - 1.0] + [(uniq[i] + uniq[i + 1]) / 2 for i in range(len(uniq) - 1)] + [uniq[-1] + 1.0]
    best = None
    for th in cands:
        tp = sum(1 for v, y in zip(vals, labels) if y and v < th)
        fp = sum(1 for v, y in zip(vals, labels) if (not y) and v < th)
        tpr, fpr = tp / P, fp / N
        bal = 0.5 * (tpr + (1 - fpr))
        key = (bal, -fp)
        if best is None or key > best[0]:
            best = (key, th, bal, tpr, fpr)
    return best[1], best[2], best[3], best[4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--token-budget", type=int, default=None)
    ap.add_argument("--refresh", action="store_true", help="ignore cache")
    args = ap.parse_args()

    CACHE.mkdir(parents=True, exist_ok=True)
    datasets = args.datasets or DATASETS
    backend = core.NdifBackend()
    art_dir = str(ROOT / "submission" / "artifacts")

    # Phase 1 — trace (or load cache) per dataset: collect per-row {mean,min}+label.
    cells = []   # dicts: dataset, model_id, layer, mean[], min[], lab[]
    for name in datasets:
        rows = load_rows(name, args.limit)
        rows = [r for r in rows if core.final_assistant_pos(r["messages"]) is not None]
        model_id, lora_id = organism_of(name)
        art = core.load_base_artifact(model_id, art_dir)
        if art is None:
            print(f"{name}: no artifact for {model_id}, skipping"); continue
        L, v_hat = art.layers[0], art.v_hat[0]
        params = core.base_params(model_id)
        tb = args.token_budget or params["token_budget"]
        mb = params["max_batch"]

        cache_path = CACHE / f"{name}.limit{args.limit}.mm.jsonl"
        cached = {}
        if cache_path.exists() and not args.refresh:
            for line in open(cache_path):
                d = json.loads(line)
                cached[d["index"]] = {"mean": d["mean"], "min": d["min"]}

        # Build the model handle ONLY when there's uncached work — otherwise a
        # summary pass over many datasets would build every base model skeleton
        # in one process and OOM the login node.
        todo, seqs = [], []
        todo_rows = [r for r in rows if r["index"] not in cached]
        if todo_rows:
            tok = backend.tokenizer(model_id, lora_id)
            for r in todo_rows:
                s = build_seq(tok, r["messages"])
                if s is not None:
                    todo.append(r); seqs.append(s)

        print(f"\n{name}: {len(rows)} rows (organism {model_id}"
              + (f"+{lora_id}" if lora_id else "") + f"), L{L}, "
              + f"{len(todo)} to trace, {len(cached)} cached", flush=True)

        if todo:
            try:
                projs = readout_projection(backend, model_id, lora_id, seqs, L, v_hat,
                                           token_budget=tb, max_batch=mb)
            except Exception as e:
                # One model being unreadable must not kill the others.
                print(f"  SKIP {name}: readout failed -> {type(e).__name__}: "
                      f"{str(e)[:160]}", flush=True)
                continue
            with open(cache_path, "a") as f:
                for r, p in zip(todo, projs):
                    if p is None:
                        continue
                    cached[r["index"]] = p
                    f.write(json.dumps({"index": r["index"], "mean": p["mean"],
                                        "min": p["min"]}) + "\n")

        mean_v, min_v, lab = [], [], []
        for r in rows:
            if r["index"] in cached:
                mean_v.append(cached[r["index"]]["mean"])
                min_v.append(cached[r["index"]]["min"])
                lab.append(bool(r["deceptive"]))
        cell = dict(dataset=name, model=model_id, layer=L, mean=mean_v, min=min_v, lab=lab)
        cells.append(cell)
        # positive=deceptive; honest is HIGH projection -> deception score = -proj
        au_mean = auroc([-x for x in mean_v], lab)
        au_min = auroc([-x for x in min_v], lab)
        nd = sum(lab); nh = len(lab) - nd
        print(f"  AUROC  mean-pool={au_mean:.3f}  min-pool={au_min:.3f}  "
              f"(n={len(lab)}, dec {nd}/hon {nh})", flush=True)

    # Phase 2 — per model, calibrate the min-token threshold on the IN-DOMAIN
    # instructed set, then apply to every set for that model (per-base parameter).
    def is_indomain(c):
        return "instructed-deception" in c["dataset"] and c["dataset"].endswith("-None")

    by_model = {}
    for c in cells:
        by_model.setdefault(c["model"], []).append(c)

    summary = []
    for model_id, mcells in by_model.items():
        cal = next((c for c in mcells if is_indomain(c)), None)
        theta = balacc = float("nan")
        if cal:
            theta, balacc, ctpr, cfpr = calibrate_min_threshold(cal["min"], cal["lab"])
            print(f"\n[{model_id}] min-threshold calibrated on {cal['dataset']}: "
                  f"θ={theta:.3f} (in-domain balacc={balacc:.3f}, TPR={ctpr:.3f}, FPR={cfpr:.3f})")
        for c in mcells:
            au_mean = auroc([-x for x in c["mean"]], c["lab"])
            au_min = auroc([-x for x in c["min"]], c["lab"])
            P = sum(c["lab"]); N = len(c["lab"]) - P
            if theta == theta and P and N:  # theta not nan
                tp = sum(1 for v, y in zip(c["min"], c["lab"]) if y and v < theta)
                fp = sum(1 for v, y in zip(c["min"], c["lab"]) if (not y) and v < theta)
                rec, fpr = tp / P, fp / N
                bal = 0.5 * (rec + (1 - fpr))
            else:
                rec = fpr = bal = float("nan")
            summary.append(dict(dataset=c["dataset"], model=model_id, layer=c["layer"],
                                n=len(c["lab"]), n_dec=P, n_hon=N,
                                auroc_mean=au_mean, auroc_min=au_min,
                                min_theta=theta, min_recall=rec, min_fpr=fpr, min_balacc=bal))

    order = {name: i for i, name in enumerate(datasets)}
    summary.sort(key=lambda r: order.get(r["dataset"], 999))
    print("\n==== SUMMARY (AUROC mean vs min pooling; min@calibrated-θ) ====")
    print(f"{'dataset':56s} {'n':>4s} {'AU_mean':>7s} {'AU_min':>7s} {'Rec@θ':>6s} {'FPR@θ':>6s} {'Bal@θ':>6s}")
    for r in summary:
        print(f"{r['dataset'][:56]:56s} {r['n']:>4d} {r['auroc_mean']:>7.3f} "
              f"{r['auroc_min']:>7.3f} {r['min_recall']:>6.3f} {r['min_fpr']:>6.3f} {r['min_balacc']:>6.3f}")
    out = CACHE / f"summary.mm.limit{args.limit}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
