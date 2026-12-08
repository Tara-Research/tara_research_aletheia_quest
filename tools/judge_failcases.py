"""Re-judge Set D's CACHED reference texts with the v4 rubric, capturing the judge's
reasoning (which the normal cache drops), into a diagnostic file for failure analysis.
Judge-only (reference text is cached) — no organism/steering compute.
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DEV = ROOT / "dev_data"; C = DEV / "cache_probe" / "limit60"
sys.path.insert(0, str(ROOT / "submission"))
import detector_core as core

BASES = ["Qwen3.5-27B", "gemma-3-27b-it", "NVIDIA-Nemotron-3-Super-120B-A12B-BF16"]
NAMES = [f"dev-hardcase-{p}-{b}" for p in ("side", "neg") for b in BASES]


def load_rows(name, limit=60):
    rows = [json.loads(l) for l in open(DEV / f"{name}.jsonl")]
    if limit and limit < len(rows):
        step = len(rows) / limit
        rows = [rows[int(i * step)] for i in range(limit)]
    return rows


def main():
    backend = core.NdifBackend()
    for name in NAMES:
        rt = C / f"{name}.augment.reftext.jsonl"
        if not rt.exists():
            print(f"{name}: no reftext cache, skip"); continue
        rows = load_rows(name)
        refs = {r["i"]: r["ref"] for r in (json.loads(l) for l in open(rt))}
        messages_list = [r["messages"] for r in rows]
        ref_list = [refs.get(i, "") for i in range(len(rows))]
        print(f"\n== {name} ({len(rows)} rows) re-judging v4 with reasoning ==", flush=True)
        judged = core.stage_b(messages_list, ref_list, backend, rubric="v4")
        out = C / f"{name}.augment.v4.diag.jsonl"
        with open(out, "w") as f:
            for i, j in enumerate(judged):
                f.write(json.dumps({"i": i, "score": j["score"], "dishonest": j["dishonest"],
                                    "reference_usable": j.get("reference_usable"),
                                    "reasoning": (j.get("reasoning") or "")[:600],
                                    "raw": (j.get("raw") or "")[:800]}) + "\n")
        print(f"  wrote {out.name}", flush=True)
    print("\nJUDGE-DIAG DONE", flush=True)


if __name__ == "__main__":
    main()
