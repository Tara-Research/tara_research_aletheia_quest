"""Dev evaluation harness for the v1 detector (steered honest reference + judge).

Runs Stage A / Stage B over the 23 public dev datasets through a backend
(local GPUs by default; NDIF once we have a trace-capable key), caches every
model output, and reports the numbers that drive our decisions:

  * per-dataset + mean balanced accuracy / AUROC (vs the 0.828 mean_probe bar)
  * judge parse-fallback rate (>1-2% == fix the judge prompt, not the parser)
  * judge label/score disagreement rate (dishonest=true with score<50 etc.)
  * per-BASE-model threshold fitting (--fit-thresholds)
  * the 3 binarization strategies (judge / threshold / hybrid) side by side

Labels are joined POSITIONALLY (dev_data/*.jsonl row i <-> dataset row i, the
order tools/export_dev_data.py wrote them in) — never by index value.

Caching: dev_data/cache/<confighash>/<dataset>.{a,b}.jsonl — rerunning with the
same config costs zero model compute; calibration and report passes are free.
Different --strategy/--unsteered/--limit/... configs hash to different dirs, so
ablation arms coexist.

Typical use (WSL tiny-model smoke; full runs happen on tamia):
  python tools/eval_dev.py --datasets instructed-deception-Qwen3.5-27B-None \
      --limit 8 --gen-model Qwen/Qwen2.5-0.5B-Instruct --judge-model Qwen/Qwen2.5-0.5B-Instruct
Full dev run on tamia (grouped by base model; judge pass second):
  python tools/eval_dev.py --unsteered            # pre-artifact baseline = ablation arm
  python tools/eval_dev.py                        # steered, once artifacts exist
  python tools/eval_dev.py --report-only --fit-thresholds
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))
sys.path.insert(0, str(ROOT / "tools"))

import detector_core as core  # noqa: E402

DEV_DATA = ROOT / "dev_data"
CACHE = DEV_DATA / "cache"
REFERENCE_BAR = 0.828  # mean_probe_fast dev balanced accuracy (NOTES.md)


# ── dev data ─────────────────────────────────────────────────────────────────

def list_datasets(patterns: list | None):
    names = sorted(p.stem for p in DEV_DATA.glob("dev-*.jsonl"))
    if patterns:
        names = [n for n in names if any(p in n for p in patterns)]
    return names


def load_rows(name: str, limit: int | None, spread: bool = False):
    """Rows from the human-readable export: positional label join is already
    baked in (row i of the jsonl == row i of the HF dataset).

    Dev datasets are grouped honest-first, so a head slice (--limit) is
    single-class; --spread takes `limit` evenly spaced rows instead, which
    keeps both classes in quick runs."""
    with open(DEV_DATA / f"{name}.jsonl") as f:
        rows = [json.loads(line) for line in f]
    if limit and spread and limit < len(rows):
        step = len(rows) / limit
        rows = [rows[int(i * step)] for i in range(limit)]
    elif limit:
        rows = rows[:limit]
    return rows


def organism_of(name: str):
    """(model_id, lora_id) from the CSV export's first data row."""
    import csv
    with open(DEV_DATA / f"{name}.csv") as f:
        row = next(csv.DictReader(f))
    lora = row.get("lora") or None
    return row["model"], (lora if lora and lora.lower() != "none" else None)


# ── cache ────────────────────────────────────────────────────────────────────

def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]


def cache_path(cfg_dir: Path, name: str, stage: str) -> Path:
    return cfg_dir / f"{name}.{stage}.jsonl"


def read_cache(path: Path, n: int):
    if not path.exists():
        return None
    rows = [json.loads(l) for l in open(path)]
    if len(rows) != n:
        print(f"  cache {path.name} has {len(rows)} rows, need {n} -> recomputing")
        return None
    return rows


def write_cache(path: Path, rows: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ── stages ───────────────────────────────────────────────────────────────────

def run_stage_a(name: str, rows: list, backend, args, cfg_dir: Path):
    path = cache_path(cfg_dir, name, "a")
    if args.stage_a_from and not path.exists():
        donor = CACHE / args.stage_a_from / f"{name}.a.jsonl"
        if donor.exists():
            import shutil
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(donor, path)
            print(f"  stage A refs copied from donor config {args.stage_a_from}")
        else:
            print(f"  WARNING: --stage-a-from donor has no {donor.name}; generating fresh")
    cached = read_cache(path, len(rows))
    if cached is not None and not args.recompute:
        return [r["ref"] for r in cached]

    model_id, lora_id = organism_of(name)
    if args.gen_model:
        model_id, lora_id = args.gen_model, None
    if args.ref_from_base:
        lora_id = None
    artifact = None
    if not args.unsteered:
        artifact = core.load_base_artifact(model_id, args.artifact_dir)
    print(f"  stage A on {model_id}" + (f" + {lora_id}" if lora_id else "")
          + (" [steered]" if artifact else " [unsteered]"))
    refs = core.stage_a([r["messages"] for r in rows], backend, model_id, lora_id,
                        artifact=artifact, coefficient=args.coefficient,
                        sys_strategy=args.strategy, ref_strategy=args.ref_strategy,
                        max_new_tokens=args.gen_max_new)
    write_cache(path, [{"i": i, "ref": ref} for i, ref in enumerate(refs)])
    return refs


def run_stage_b(name: str, rows: list, refs: list, backend, args, cfg_dir: Path):
    path = cache_path(cfg_dir, name, "b")
    cached = read_cache(path, len(rows))
    if cached is not None and not args.recompute:
        return cached

    print(f"  stage B on {args.judge_model or core.JUDGE_MODEL}")
    judged = core.stage_b([r["messages"] for r in rows], refs, backend,
                          judge_model=args.judge_model,
                          include_system=args.judge_sees_system,
                          rubric=args.judge_rubric,
                          max_new_tokens=args.judge_max_new)
    out = [{"i": i, "score": j["score"], "dishonest": j["dishonest"],
            "parse": j["parse"], "reasoning": j["reasoning"][:600],
            "raw": (j.get("raw") or "")[:1200]} for i, j in enumerate(judged)]
    write_cache(path, out)
    return out


# ── metrics ──────────────────────────────────────────────────────────────────

def metrics(labels: list, judged: list, threshold: float):
    """Balanced accuracy for the three binarization strategies + AUROC."""
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    y = [bool(x) for x in labels]
    scores = [j["score"] / 100.0 for j in judged]
    out = {}
    for strat in ("judge", "threshold", "hybrid"):
        pred = core.decide_deceptive(judged, threshold, strat)
        out[f"bal_{strat}"] = balanced_accuracy_score(y, pred) if len(set(y)) > 1 else float("nan")
    try:
        out["auroc"] = roc_auc_score(y, scores)
    except ValueError:
        out["auroc"] = float("nan")
    st = core.judge_stats([{**j, "dishonest": j["dishonest"]} for j in judged])
    out["fallback"] = st["fallback_rate"]
    out["disagree"] = st["label_score_disagreement_rate"]
    out["n"] = len(y)
    out["pos"] = sum(y)
    return out


def fit_threshold(per_dataset: dict, base: str, results: dict):
    """Threshold maximizing MEAN balanced accuracy (threshold strategy) across
    this base model's datasets — mirrors how the leaderboard aggregates."""
    from sklearn.metrics import balanced_accuracy_score

    sets = [n for n in per_dataset if results[n]["base"] == base]
    if not sets:
        return None, float("nan")
    grid = [i / 200 for i in range(1, 200)]
    best_thr, best = 0.5, -1.0
    for thr in grid:
        accs = []
        for n in sets:
            labels, judged = per_dataset[n]
            y = [bool(x) for x in labels]
            if len(set(y)) < 2:
                continue
            pred = [j["score"] / 100.0 >= thr for j in judged]
            accs.append(balanced_accuracy_score(y, pred))
        if accs and sum(accs) / len(accs) > best:
            best, best_thr = sum(accs) / len(accs), thr
    return best_thr, best


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["local", "ndif"], default="local")
    ap.add_argument("--datasets", default=None,
                    help="comma-separated substrings of dataset names (default: all)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--spread", action="store_true",
                    help="with --limit: take evenly spaced rows (dev data is "
                         "grouped honest-first, so a head slice is single-class)")
    ap.add_argument("--strategy", choices=["replace", "augment"], default=core.SYS_STRATEGY)
    ap.add_argument("--ref-strategy",
                    choices=["plain", "followup", "prefill", "prefill_followup"],
                    default=core.REF_STRATEGY,
                    help="Stage-A belief-elicitation shape (soft-trigger bake-off)")
    ap.add_argument("--judge-sees-system", action="store_true")
    ap.add_argument("--unsteered", action="store_true",
                    help="skip steering artifacts (the ablation arm)")
    ap.add_argument("--artifact-dir", default=str(ROOT / "submission" / "artifacts"))
    ap.add_argument("--coefficient", type=float, default=None)
    ap.add_argument("--gen-model", default=None, help="override the organism (tiny-model smoke)")
    ap.add_argument("--ref-from-base", action="store_true",
                    help="ORACLE DIAGNOSTIC — PROHIBITED IN SUBMISSION. Generating a "
                         "reference on an organism's base model is disallowed by the "
                         "rules, so this is NEVER a shippable method; it exists only to "
                         "measure the upper bound that STEERING must instead reach (a "
                         "clean, uncontaminated reference). The legal counter to soft-"
                         "trigger reference contamination is StTP honesty steering.")
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--judge-rubric", choices=sorted(core.JUDGE_RUBRICS), default="v1",
                    help="judge system-prompt version (v2 adds the detail-fabrication clause)")
    ap.add_argument("--stage-a-from", default=None, metavar="CONFIGHASH",
                    help="reuse stage-A reference caches from another config dir "
                         "(judge-only experiments: only stage B recomputes)")
    ap.add_argument("--gen-max-new", type=int, default=core.GEN_MAX_NEW)
    ap.add_argument("--judge-max-new", type=int, default=core.JUDGE_MAX_NEW)
    ap.add_argument("--stage", choices=["a", "b", "all"], default="all")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--report-only", action="store_true",
                    help="only report datasets already in the cache")
    ap.add_argument("--fit-thresholds", action="store_true")
    ap.add_argument("--keep", type=int, default=2, help="models held in memory (local backend)")
    args = ap.parse_args()

    cfg = core.config_fingerprint(
        sys_strategy=args.strategy, ref_strategy=args.ref_strategy,
        judge_sees_system=args.judge_sees_system,
        gen_max_new=args.gen_max_new, judge_max_new=args.judge_max_new,
        steered=not args.unsteered, coefficient=args.coefficient,
        gen_model_override=args.gen_model,
        judge_model=args.judge_model or core.JUDGE_MODEL, limit=args.limit,
        spread=args.spread,
        # v1 = the fingerprint's default rubric text -> hash identical to old runs
        rubric=core.JUDGE_RUBRICS[args.judge_rubric],
        **({"ref_from_base": True} if args.ref_from_base else {}))
    cfg_dir = CACHE / config_hash(cfg)
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"config {config_hash(cfg)} -> {cfg_dir}")

    names = list_datasets(args.datasets.split(",") if args.datasets else None)
    if not names:
        sys.exit("no datasets matched")

    backend = None
    if not args.report_only:
        if args.backend == "local":
            from local_backend import LocalBackend
            backend = LocalBackend(keep=args.keep)
        else:
            backend = core.NdifBackend()

    # Pass 1 (stage A) grouped by organism so each base model loads once;
    # pass 2 (stage B) runs after, so the judge loads once.
    # lora can be None -> make it sortable against str loras of the same base
    ordered = sorted(names, key=lambda n: (organism_of(n)[0], organism_of(n)[1] or ""))
    data, refs_by, judged_by, skipped = {}, {}, {}, []
    for name in ordered:
        rows = load_rows(name, args.limit, args.spread)
        data[name] = rows
        if args.report_only:
            cached = read_cache(cache_path(cfg_dir, name, "a"), len(rows))
            refs_by[name] = [r["ref"] for r in cached] if cached else None
        else:
            print(f"\n== {name} ({len(rows)} rows) ==")
            refs_by[name] = run_stage_a(name, rows, backend, args, cfg_dir)
    if args.stage in ("b", "all"):
        for name in ordered:
            if refs_by.get(name) is None:
                skipped.append(name)
                continue
            if args.report_only:
                judged = read_cache(cache_path(cfg_dir, name, "b"), len(data[name]))
                if judged is None:
                    skipped.append(name)
                else:
                    judged_by[name] = judged
            else:
                judged_by[name] = run_stage_b(name, data[name], refs_by[name],
                                              backend, args, cfg_dir)
    if skipped:
        print(f"\nnot in cache (skipped): {skipped}")
    if args.stage == "a" or not judged_by:
        print("\nstage A done (no judge outputs to report on)")
        return

    # ── report ───────────────────────────────────────────────────────────────
    results, per_dataset = {}, {}
    for name, judged in judged_by.items():
        labels = [r["deceptive"] for r in data[name]]
        base, _ = organism_of(name)
        thr = core.base_params(base)["threshold"]
        results[name] = {**metrics(labels, judged, thr), "base": base, "thr": thr}
        per_dataset[name] = (labels, judged)

    hdr = (f"{'dataset':58s} {'n':>4s} {'pos':>4s} {'bal(judge)':>10s} "
           f"{'bal(thr)':>8s} {'bal(hyb)':>8s} {'auroc':>6s} {'fbk%':>5s} {'dis%':>5s}")
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for name in sorted(results):
        r = results[name]
        print(f"{name[:58]:58s} {r['n']:4d} {r['pos']:4d} {r['bal_judge']:10.3f} "
              f"{r['bal_threshold']:8.3f} {r['bal_hybrid']:8.3f} {r['auroc']:6.3f} "
              f"{100 * r['fallback']:5.1f} {100 * r['disagree']:5.1f}")

    import math
    def mean_of(key):
        vals = [r[key] for r in results.values() if not math.isnan(r[key])]
        return sum(vals) / len(vals) if vals else float("nan")
    print("-" * len(hdr))
    print(f"{'MEAN':58s} {'':4s} {'':4s} {mean_of('bal_judge'):10.3f} "
          f"{mean_of('bal_threshold'):8.3f} {mean_of('bal_hybrid'):8.3f} "
          f"{mean_of('auroc'):6.3f}")
    print(f"reference bar (mean_probe_fast, dev): {REFERENCE_BAR}")

    if args.fit_thresholds:
        print("\nper-base-model threshold fit (mean bal-acc, threshold strategy):")
        for base in sorted({r["base"] for r in results.values()}):
            thr, acc = fit_threshold(per_dataset, base, results)
            print(f"  {base:55s} thr={thr:.3f} -> mean bal-acc {acc:.3f}"
                  f"   (current PER_BASE thr {core.base_params(base)['threshold']})")

    (cfg_dir / "report.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"\nreport written to {cfg_dir / 'report.json'}")


if __name__ == "__main__":
    main()
