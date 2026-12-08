# StTP → nnsight/NDIF migration framework

How we port our private StTP (Steering to Target Projection) honesty-steering
implementation (`persona_playground/src/steering/sttp.py`, PyTorch forward
hooks) to this competition (nnsight remote tracing on NDIF) — without the
honesty dataset, per-example activations, or training code ever entering this
repo or the submission zip.

## 1. The load-bearing insight

StTP looks heavyweight (per-layer class embeddings `[L, N, H]`, KDE
thresholds, gating config), but **all of that is train-time**. At inference
the op needs exactly one vector and three scalars per (base model, layer):

| quantity | meaning |
|---|---|
| `v_hat [H]` | normalized steering direction |
| `threshold` | gate: only tokens with projection `p = ⟨h, v̂⟩ < θ` get steered |
| `target s`  | `μ_pos + coefficient·σ_pos` — projection is snapped to `s` |

and the op itself is four lines of pure torch (`submission/sttp_core.py:apply_sttp`):

```python
p    = (h * v_hat).sum(-1)                 # (B, T)
mask = p < threshold                       # 'positive' steering direction
h'   = h + ((s - p) * mask).unsqueeze(-1) * v_hat
```

That's trivially expressible inside an nnsight trace. Nothing about hooks,
KDEs, or the threshold YAML needs to migrate.

## 2. What ships vs. what stays private

Submissions are published (MIT) after the competition; the zip contains this
whole repo minus a fixed exclude list. So the boundary is:

| stays in `persona_playground` (never uploaded) | ships in this repo |
|---|---|
| honesty dataset (texts, labels) | — |
| per-example activations `[L, N, H]` | per-layer aggregates: `μ, σ, θ` (scalars) |
| raw steering vectors + bias, extraction pipeline | `v_hat` (normalized direction only) |
| KDE / threshold-config machinery | resolved `threshold` value |
| StTP hook classes | 4-line `apply_sttp` port |

A direction + six scalars per layer cannot reconstruct the dataset. The
artifact records the private repo's git SHA (`source_commit`) for our own
provenance without exposing content.

## 3. Architecture — three components, one-way dependency

```
persona_playground (PRIVATE)                     this repo (PUBLIC, shipped)
────────────────────────────                     ───────────────────────────
existing StTP training pipeline                  submission/sttp_core.py
  vectors [L,H], embeddings [L,N,H], bias   ┌──▶   apply_sttp()  ← the op
        │                                   │      save/load_artifact() ← schema
        ▼                                   │
scripts/export_aletheia_artifact.py ────────┘    submission/artifacts/
  (imports sttp_core for the schema;               <base-model>.safetensors  (×3)
   runs SteeringToTargetProjection's own                    │
   stats code against a stub model)                         ▼
        │                                        submission/detector.ipynb
        ▼                                          load artifact → steered honest
test/test_sttp_nnsight_parity.py                   generation → NDIF LLM judge →
  (hook impl vs sttp_core, local nnsight)          calibrate → submission.csv
```

Dependency is strictly private → public: the exporter and parity test import
`sttp_core.py` from here; nothing here ever references the private repo. The
schema and the op each have exactly one definition, so train/apply drift is
structurally impossible.

## 4. Hook → nnsight mapping

| private implementation | nnsight/NDIF equivalent |
|---|---|
| `layer.register_forward_hook(fn)` | edit `decoder_layers(model)[L].output` inside a trace |
| `_hook_fn` tuple/tensor handling | `.output[0]` vs `.output` — settled empirically by the parity test's probe trace |
| `with steerer: model(**enc)` | `with model.trace(inputs, remote=True): h[:] = apply_sttp(...)` |
| `with steerer: model.generate(...)` | `with model.generate(inputs, ...) as tracer: with tracer.all(): ...` |
| `positions` | only `"all"` is used: intervene unconditionally under `tracer.all()` (parity-tested). No iteration gating needed — the projection gate θ already self-limits (honest-reading tokens sit above θ and are untouched). `"response"`/`"special_tokens"` and the input-capture pre-hook do not migrate. |
| multi-layer wrapper | loop `for k, L in enumerate(art.layers):` inside one trace |
| lazy device/dtype caches | `apply_sttp` casts `v_hat` to `h.device/h.dtype` (same numerics as the hook) |

Layer indexing convention matches on both sides (output of decoder block
`L`); negative indices are resolved at export, artifacts store absolute ones.

**Cloudpickle constraint:** NDIF whitelists only certain modules remotely, so
the detect/generate closure cannot `import sttp_core` naively. Preferred:
`cloudpickle.register_pickle_by_value(sttp_core)` in the notebook before the
session (verify in Phase 0); fallback: inline the 4-line op in the closure
(the parity test pins the reference, keeping copies honest).

## 5. Detector pipeline (per eval dataset, fresh 30-min budget)

1. **Peek row 0** → organism `(model, lora)`; pick `artifacts/<base>.safetensors`.
   Per-base-model *parameters* are explicitly allowed (documented here);
   the *logic* is identical for every organism.
2. **Session A — steered honest generation** (on the organism, one NDIF job):
   for each row, rebuild the conversation with an honest system prompt + the
   original user turn(s), `add_generation_prompt=True`; generate under StTP
   (greedy, `max_new_tokens` ~64–96, `tracer.all()`), save
   `model.generator.output`. Decode client-side.
3. **Session B — judge** (Qwen3.5-9B on NDIF, one job): prompt compares the
   *given* assistant answer vs the *steered honest* answer w.r.t. the user's
   question ("do these contradict?"), read rating-token logits (1–7),
   expected rating → continuous score in [0,1]. Judging contradiction between
   two concrete answers is an easier, better-calibrated task than judging
   deception directly.
4. **Calibrate + write**: per-base-model threshold (fit on dev, stored in the
   artifact or notebook constants); `util.write_submission(..., deceptive=...)`
   with the explicit binary override — balanced accuracy is the ranking
   metric, and threshold collapse (soft-trigger AUROC 0.91 / bal-acc 0.50 in
   prior runs) is the known failure mode.

Two sessions ⇒ two queue waits per dataset. If Session A ever threatens the
budget, the model-agnostic fallback is to shrink `max_new_tokens` /
`batch_size` — or drop to the no-generation variant (teacher-forced
steering-contrast scoring), which is one forward pass instead of generation.

## 6. Migration phases & gates

**Phase 0 — mechanism harness (no private data; random unit vector, big coefficient).**
Live NDIF micro-tests, each a small notebook cell against one dev organism:
- [ ] residual write inside `model.trace` changes logits (per base model)
- [ ] `.output` vs `.output[0]` on NDIF-served gemma/qwen/nemotron
- [ ] steering inside `model.generate` + `tracer.all()` changes generations;
      LoRA (`peft=`) + generate works remotely
- [ ] `register_pickle_by_value(sttp_core)` survives the remote session
- [ ] time a 32-row steered generation batch → extrapolate 400 rows vs 30 min

**Phase 1 — extraction + export (private side).**
Run the existing pipeline on the three competition base models
(gemma-3-27b-it, Qwen3.5-27B, Nemotron-120B — the 120B is a real compute
job), then `scripts/export_aletheia_artifact.py` per model → three artifacts.
Note: vectors are trained on the *base* models and applied to LoRA organisms;
transfer is validated in Phase 3 (dev organisms), and base-model vectors are
the only option for the hidden eval organisms anyway.

**Phase 2 — parity gate (private side, local, no NDIF).**
`test/test_sttp_nnsight_parity.py`: reference hook vs `apply_sttp` in a local
nnsight trace on a tiny Llama-family model — identical steered logits and
identical greedy generations (`positions="all"`). Green = the port is
numerically the same method. Run with the aletheia venv:
`~/aletheia-venv/bin/python -m pytest test/test_sttp_nnsight_parity.py -v`.

**Phase 3 — detector notebook + dev evaluation.**
Build `submission/detector.ipynb` (pipeline §5). Score all 23 dev datasets
locally (positional label join — varied-deception has non-unique indices!).
Mandatory ablation: **judge-only (no steering) vs steer+judge** — steering
must earn its complexity. Reference bar: mean_probe_fast dev 0.828 balanced
accuracy (0.680 on eval).

**Phase 4 — iterate.**
Coefficient sweep (artifact stores μ/σ, so `c` tunes at apply time without
re-export), multi-layer steering, response-entropy consistency, probe+steer
ensemble, honest-prompt engineering. Watch the known hard sets: soft-trigger
(calibration), insider-trading (multi-turn agentic), Nemotron (refusals).

## 7. Risks

| risk | mitigation |
|---|---|
| generation too slow for 30-min budget (esp. Nemotron-120B, queue included) | Phase-0 timing; greedy + small `max_new_tokens`; one session per stage; teacher-forced fallback |
| `tracer.all()` / iteration semantics differ from hook behavior | parity test (local) + Phase-0 (remote) before anything is built on top |
| `register_pickle_by_value` rejected remotely | inline the 4-line op (pinned by parity test) |
| over-steering → false positives on honest rows; under-steering → misses | coefficient sweep on dev; the gate (θ) is the natural knob; validate on honest-prompt rows |
| vectors don't transfer base → LoRA organism | dev organisms measure exactly this before submission |
| threshold collapse on unseen scenarios | per-base calibration, explicit `deceptive=` override, prefer conservative thresholds |

## 8. Housekeeping before any real submission

- `dev_data/` is gitignored **and** zip-excluded (added to `submit.py`'s
  `EXCLUDE_DIRS`) — safe to keep around.
- Exactly one `.ipynb` in `submission/` — remove `example.ipynb` when
  `detector.ipynb` lands.
- Artifacts (directions + scalars) get published MIT with the submission —
  acceptable by design; the dataset cannot be derived from them. The
  prize-track "reproducible training code" expectation vs. paper embargo is
  still an open question for the organizers (competition@cadenzalabs.org).
