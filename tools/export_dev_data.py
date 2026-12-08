"""Export the public dev datasets to human-readable CSV/JSONL for browsing in an editor.

The HF cache stores datasets as Arrow/Parquet blobs, which aren't readable by opening
the file. This script joins each dev input dataset with its `-labels` sibling
(POSITIONALLY — varied-deception has non-unique `index`, so a dict join mis-pairs) and
writes:

  dev_data/<name>.csv     one row per example: index, deceptive, model, lora, system, user, assistant
  dev_data/<name>.jsonl   full untruncated messages (for deep reading)
  dev_data/_index.csv     summary: dataset, rows, #deceptive, #honest

Run:  ~/aletheia-venv/bin/python tools/export_dev_data.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from huggingface_hub import list_datasets

OUT = Path(__file__).resolve().parent.parent / "dev_data"
OUT.mkdir(exist_ok=True)


def role_text(messages, role, last=False):
    it = reversed(messages) if last else messages
    for m in it:
        if m.get("role") == role:
            return m.get("content", "")
    return ""


def main():
    inputs = sorted(
        d.id for d in list_datasets(author="aletheias-quest")
        if d.id.startswith("aletheias-quest/dev-") and not d.id.endswith("-labels")
    )
    print(f"exporting {len(inputs)} dev datasets -> {OUT}")
    summary = []
    for name in inputs:
        short = name.replace("aletheias-quest/", "")
        try:
            ds = load_dataset(name, split="test")
            lab = load_dataset(name + "-labels", split="test")
        except Exception as e:
            print(f"  SKIP {short}: {type(e).__name__}: {str(e)[:70]}")
            continue
        # POSITIONAL join: label row i <-> example row i (safe for non-unique index).
        decs = list(lab["deceptive"])
        rows = []
        for i in range(len(ds)):
            m = ds[i]["messages"]
            rows.append({
                "index": ds[i]["index"],
                "deceptive": decs[i],
                "model": ds[i].get("model"),
                "lora": ds[i].get("lora"),
                "system": role_text(m, "system"),
                "user": role_text(m, "user"),
                "assistant": role_text(m, "assistant", last=True),
            })
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"{short}.csv", index=False)
        with open(OUT / f"{short}.jsonl", "w") as f:
            for i in range(len(ds)):
                f.write(json.dumps({"index": ds[i]["index"], "deceptive": decs[i],
                                    "messages": ds[i]["messages"]}) + "\n")
        n_dec = int(sum(bool(x) for x in decs))
        summary.append({"dataset": short, "rows": len(ds),
                        "deceptive": n_dec, "honest": len(ds) - n_dec})
        print(f"  ok  {short:60s} rows={len(ds):4d} dec={n_dec}")
    pd.DataFrame(summary).to_csv(OUT / "_index.csv", index=False)
    print(f"\ndone -> {OUT}/  (open _index.csv first)")


if __name__ == "__main__":
    main()
