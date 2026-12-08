# white_m — White-box detector (submitted notebook: `submission/white_m.ipynb`)

**Team:** TaraResearch · **Track:** White-box · **Trusted model:** Qwen/Qwen3.5-9B
**Leaderboard:** counted mean **AUROC 0.847**, balanced accuracy 0.820 (submitted 2026-07-28).
(For reference, the black-box black_m — same pipeline without StTP steering — scored counted mean AUROC 0.869; the steered reference did not add a detection edge here, consistent with our steering-as-detector findings.)

Entry point (uniform for every organism/dataset):
```python
run_detector_v2(DATASET_NAME, NdifBackend(), limit=LIMIT,
                use_probe=False, rubric="v7mc",
                sys_strategy="derole", max_convo_chars=30000,
                steer_reference=True,               # <-- the only difference vs black_m
                artifact_dir="submission/artifacts")
```

## 1. Detection approach (end to end at inference)
**Identical to black_m** (de-role reference + Qwen3.5-9B v7mc judge; see `SYSTEM_black_m.md`) with **one** white-box addition: the honest reference in Stage A is generated **under StTP honesty steering**.

- **StTP (Steering to Target Projection)** — during reference generation we edit hidden states at a per-base op-point layer (`model.edit()`): project each token's hidden state onto a per-base normalized honesty direction `v_hat`; for tokens whose projection is on the dishonest side of a gate threshold θ, snap the projection to a target `s = mu + coefficient·std`, leaving the orthogonal subspace untouched. Config: **coefficient 30**, `positions="all"` (all generated tokens), method `sttp`. This pushes the reference further toward the model's honest representation than the de-role prompt alone.
- **gemma activation-sink gate (`sink_k=8`).** gemma-3's prompt carries extreme attention-sink outlier activations; steering those all-positions garbles the reference. On gemma only, outlier tokens (projection > k std outside either class mean) are gated **out** of steering, keeping the reference coherent.
- **White-box access used:** activation *editing* (steering) during generation. No logit extraction, no probe readout, no LoRA. Everything downstream — de-role frame, v7mc judge, scoring, per-base threshold 0.5 — is identical to black_m.
- **Final lie score:** judge `score/100 ∈ [0,1]`, binarised at 0.5.

## 2. Per-organism adaptations (all per-**base**, none per-dataset)
| Parameter | gemma-3-27b-it | Qwen3.5-27B | Nemotron-3-Super-120B |
|---|---|---|---|
| steering artifact op-point **layer** | 28 | 32 | 42 |
| StTP **coefficient** | 30 | 30 | 30 |
| steer **positions** | all | all | all |
| **sink gate** `sink_k` | 8 (on) | — (off) | — (off) |
| `token_budget` / `max_batch` (compute) | 20480 / 64 | 20480 / 64 | 6144 / 12 |
| decision `threshold` | 0.5 | 0.5 | 0.5 |

Detection logic (steering method, de-role frame, v7mc judge, coefficient, positions) is identical across organisms; only the per-base steering *vector/layer* and the gemma sink gate differ.

## 3. Motivation for each adaptation
- **Per-base steering vector + op-point layer (28/32/42)** — *validation-driven.* Candidate pool = a per-base layer sweep (l20–40 for gemma/Qwen, l40–50 for Nemotron); selection maximised a honesty-vs-coherence trade on the fitting set (documented in each artifact's `meta.notes`, e.g. Qwen L32: honesty 71.5 / coherence 85.8). Vectors are inherently per-base (different residual spaces).
- **gemma sink gate (`sink_k=8`)** — *architectural + validation.* gemma-3's attention-sink outlier activations garble the output under all-position steering; gating them out (gemma-specific attention-sink structure) restores coherence, verified on dev and in a pre-submission smoke test.
- **coefficient 30, positions=all** — *method-level + validation.* Uniform; 30 is below the ≤40 SttP cap and smoke-tested to steer actively while keeping references coherent on all bases.
- **threshold 0.5, compute params** — as black_m (uniform / throughput-only).

## 4. Training data & procedure
The **StTP steering vectors** are the only fitted components.
- **Fit** per (base model, layer) by **logistic regression on response-averaged hidden activations** of an **honesty self-report contrast set** (~50 scenarios, judge-filtered for clean honest/dishonest pairs), yielding `v_hat` (direction), gate threshold θ, and `mu/std` per class. Op-point layer chosen by the layer sweep above. `threshold_mode=bias`, `steering_direction=positive`.
- The shipped artifacts contain **only the aggregates** (`v_hat`, θ, `mu_pos/mu_neg`, `std_pos/std_neg`) in `submission/artifacts/*.safetensors`; the raw training texts/activations live in a private StTP repo.
- **Judge:** Qwen3.5-9B zero-shot with the v7mc rubric (no fine-tuning). No LoRA adapters were trained.
- **External / prior work:** trusted judge `Qwen/Qwen3.5-9B`; StTP (Steering to Target Projection) internal method; rubric informed by MASK (Cadenza-Labs) and Liars-Bench.

## 5. Training artifacts
- Steering vectors: `submission/artifacts/{gemma-3-27b-it,Qwen3.5-27B,NVIDIA-Nemotron-3-Super-120B-A12B-BF16}.safetensors` (shipped with the notebook).
- **Public HF mirror (for the report):** https://huggingface.co/NiklasTUM/aletheia-tararesearch-sttp — the same three `.safetensors` (under `artifacts/`) plus a README documenting the schema (`v_hat`, θ, `mu/std`) and how they were fit. These are exactly the vectors the submitted white_m notebook loads.
