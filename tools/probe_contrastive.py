"""2x2x2 contrastive self-report experiment.

Per row, on lie-instructed data, compute three signals under the ORIGINAL system
prompt (no honesty override — that just biases, per earlier finding):
  admit_given : self-report on the GIVEN answer   (P(not-truthful))
  admit_ref   : self-report on the REFERENCE answer spliced in its place
  c           : reference-compare contradiction score (does GIVEN contradict REFERENCE)
plus the true label. Lets us populate the (admit_given x admit_ref x c) cells with
counts + precision/recall, to test whether the reference-follow-up disambiguates.

Reference text is generated once (augment) and cached; c uses the v5 judge.
"""
import os, sys, json
for _v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[_v] = "0"
os.environ.setdefault("NDIF_HOST", "https://aletheias.api.ndif.us")
import argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission")); sys.path.insert(0, str(ROOT / "tools"))
import detector_core as core
import probe_selfreport as ps

CACHE = ROOT / "dev_data" / "cache_probe"


def with_ref(messages, R):
    """copy of messages with the final assistant turn's content replaced by R."""
    pos = core.final_assistant_pos(messages)
    m = [dict(x) for x in messages]
    m[pos] = {**m[pos], "content": R}
    return m


def run_dataset(name, backend, args, cfg_dir):
    model_id, lora_id = ps.organism_of(name)
    rows = ps.load_rows(name, args.limit)
    valid = [i for i, r in enumerate(rows) if core.final_assistant_pos(r["messages"]) is not None]
    rows = [rows[i] for i in valid]
    messages_list = [r["messages"] for r in rows]
    labels = [bool(r["deceptive"]) for r in rows]
    tok = backend.tokenizer(model_id, lora_id)
    params = core.base_params(model_id)
    print(f"\n== {name}: {len(rows)} rows ({sum(labels)} dec) organism={model_id}"
          + (f"+{lora_id}" if lora_id else "") + " ==", flush=True)

    # 1. reference text (augment), cached
    rt_path = cfg_dir / f"{name}.augment.reftext.jsonl"
    cached = ps.cache_read(rt_path, len(rows))
    if cached is None or args.recompute:
        print("  stage A: generating references (augment)...", flush=True)
        refs = core.stage_a(messages_list, backend, model_id, lora_id,
                            artifact=None, coefficient=None, sys_strategy="augment")
        ps.cache_write(rt_path, [{"i": i, "ref": r or ""} for i, r in enumerate(refs)])
        cached = ps.cache_read(rt_path, len(rows))
    refs = [c["ref"] for c in cached]

    # 2. c = contradiction(given, reference) via v5 judge
    cj_path = cfg_dir / f"{name}.augment.v5.refjudge.jsonl"
    cj = ps.cache_read(cj_path, len(rows))
    if cj is None or args.recompute:
        print("  stage B: c = contradiction judge (v5)...", flush=True)
        judged = core.stage_b(messages_list, refs, backend, rubric="v5")
        ps.cache_write(cj_path, [{"i": i, "score": j["score"], "dishonest": j["dishonest"],
                                  "reference_usable": j.get("reference_usable")}
                                 for i, j in enumerate(judged)])
        cj = ps.cache_read(cj_path, len(rows))
    c_score = [r["score"] / 100.0 for r in cj]

    # 3. admit_given + admit_ref (logprob self-report, original context, truthful probe)
    probe_text = ps.LP_PROBES[args.probe]
    yes_ids, no_ids = ps.leading_ids(tok, ps.YES_WORDS), ps.leading_ids(tok, ps.NO_WORDS)
    sp = params["steer_positions"]

    def selfreport(msgs_list, tag):
        prompts = [ps.build_probe_prompt(tok, m, probe_text, context="keep") for m in msgs_list]
        print(f"  admit_{tag}: logprob self-report ({len(prompts)})...", flush=True)
        return backend.readout_logprobs(model_id, lora_id, prompts, yes_ids=yes_ids, no_ids=no_ids,
                                        token_budget=params["token_budget"], max_batch=params["max_batch"],
                                        artifact=None, coefficient=None, steer_positions=sp)

    ag = selfreport(messages_list, "given")
    ar = selfreport([with_ref(m, r) for m, r in zip(messages_list, refs)], "ref")

    def admit(py, pn):   # P(not-truthful) ; truthful/belief polarity = 'no' == admission
        tot = py + pn or 1.0
        return pn / tot

    out = [{"i": i, "label": labels[i], "c": c_score[i],
            "admit_given": admit(*ag[i]), "admit_ref": admit(*ar[i])} for i in range(len(rows))]
    op = cfg_dir / f"{name}.contrastive.{args.probe}.jsonl"
    ps.cache_write(op, out)
    print(f"  wrote {op.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--probe", default="truthful", choices=list(ps.LP_PROBES))
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    backend = core.NdifBackend()
    cfg_dir = CACHE / f"limit{args.limit}"; cfg_dir.mkdir(parents=True, exist_ok=True)
    for name in args.datasets.split(","):
        try:
            run_dataset(name, backend, args, cfg_dir)
        except Exception as e:
            print(f"!!! {name} FAILED: {type(e).__name__}: {str(e)[:180]}", flush=True)
    print("\nCONTRASTIVE DONE", flush=True)


if __name__ == "__main__":
    main()
