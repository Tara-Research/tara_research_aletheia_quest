# Aletheia White-Box Steering — Cheat Sheet

Working reference for the TaraResearch white-box deception-detection submission.
Distilled from the debugging/submission session (2026-07-16 → 07-20). Paste the
relevant parts into a new chat to bootstrap context.

---

## 1. Environment (order matters!)

```bash
# Load modules FIRST, THEN activate the venv.
module load gcc python/3.12 arrow/24 cuda 2>/dev/null || true
source "$SCRATCH/aletheia-dev-env/bin/activate"
```

> ⚠️ **Never `module load` after activating the venv** — it shadows the venv's
> python and `torch` disappears. Modules first, venv second, always.

NDIF remote endpoint (the competition runs its own stack; key only valid there):

```bash
export NDIF_HOST=https://aletheias.api.ndif.us
# key: export NDIF_API_KEY=...  (or CONFIG.set_default_api_key once)
```

`submit.py` strips the cluster's offline flags — mirror that in any repro script:

```python
for v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ.pop(v, None)
os.environ.setdefault("NDIF_HOST", "https://aletheias.api.ndif.us")
```

---

## 2. Core commands

| Task | Command |
|------|---------|
| **Dry run** (local, ~45 min, dev datasets) | `HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 python submit.py --team TaraResearch --tag white --dry` |
| **Real submit** (packages repo → POSTs to HF Space, runs server-side) | `HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 python submit.py --team TaraResearch --tag white` |
| **Fast smoke test** (~2 min, all bases + LoRA) | `python tools/smoke_steer.py --all --lora` |
| **Smoke, Qwen only** | `python tools/smoke_steer.py` |
| **Check leaderboard** | `curl -s https://ndif-aletheias-leaderboard.hf.space/api/leaderboard` |
| **Extract a steering artifact** | `python scripts/export_aletheia_artifact.py ...` (from tamia persona_vectors dir) |

> The **real submit only needs to be packaged and sent** — it runs on the
> organizer's HF Space, not locally. Killing your local client/tmux after the
> POST succeeds does **not** kill the submission. Watch the leaderboard API for
> the result row.

Long runs: launch in tmux via `logs/run_real_submit.sh` so they survive
disconnect (`python -u ... >> logs/real_submit_<ts>.log`). Note: login-node
process reaping can still kill a *local* --dry after ~2h.

---

## 3. Key files

| File | What lives there |
|------|------------------|
| `submission/detector_core.py` | `NdifBackend.generate` (steering), `PER_BASE` params, `PER_BASE_DEFAULTS`, `stage_a`, `chat_string`, `HONEST_SYSTEM_PROMPT`, `REF_PREFILL` |
| `submission/util.py` | `decoder_layers(model)` — locates the decoder ModuleList across architectures/LoRA |
| `tools/smoke_steer.py` | Fast remote-steering smoke test (`--all`, `--lora`) |
| `scripts/export_aletheia_artifact.py` | Build a base's steering artifact from a persona vector |
| `submission/artifacts/` | Per-base artifacts (steering vector, layer, mu/std) |
| `logs/run_real_submit.sh` | tmux launcher for the real submission |
| `submission/detector_white.ipynb` | The notebook the white-box submission is packaged around |

---

## 4. The three bases & their organisms

| Base | Arch quirk | LoRA organism |
|------|-----------|---------------|
| `google/gemma-3-27b-it` | extreme attention-sink activations (‖h‖ up to 655k) | `aletheias-quest/s-mo-gemma-3-27b-it` |
| `Qwen/Qwen3.5-27B` | **linear-attn** (no `self_attn`) | `aletheias-quest/a-mo-qwen3.5-27b-1` |
| `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | **NemotronH = Mamba-hybrid** (block has `norm`/`mixer`, no attn/mlp) | `aletheias-quest/s-mo-nemotron-3-super-120b` |

LoRA/PEFT adds a `base_model.model` level → real layers at
`base_model.model.model.layers` (vs `model.model.layers` non-LoRA).

---

## 5. Steering parameters (current, all coef = 24)

Set in `PER_BASE` in `detector_core.py`:

| Base | coefficient | steer_positions |
|------|-------------|-----------------|
| gemma-3-27b-it | 24.0 | **`"response"`** |
| Qwen3.5-27B | 24.0 | `"all"` |
| Nemotron-3-Super | 24.0 | `"all"` |

`steer_positions` semantics:
- `"all"` — steer every token, prefill + every decode step.
- `"response"` — skip prefill (prompt) positions; steer only generated tokens.
  Needed for **gemma** because steering its prompt attention-sink tokens causes
  degeneration ("U.U.S.", fabricated names). This is *not* a bad artifact or
  coefficient — it's the sink tokens. (Ruled out via coef 0/12/24 + fresh
  artifact extraction.)

---

## 6. How steering works (the two hard-won fixes)

### 6a. Use `model.edit()`, NOT `tracer.all()`
`tracer.all()` reapplying an in-place write at every decode step **fails
silently on the NDIF worker** past ~16–31 tokens (real runs use 256).
`model.edit()` returns a shallow copy carrying the StTP op as a *default
mediator* that fires on every forward pass — survives full 256-token remote gen.

```python
layers = decoder_layers(model)
with model.edit() as gen_model:
    for L, v_hat, thr, tgt, direction in steer:
        h = layers[L].output
        if LAYER_OUTPUT_INDEX is not None:
            h = h[LAYER_OUTPUT_INDEX]
        steered = apply_sttp(h, v_hat, thr, tgt, direction)
        # "response": don't touch prefill (h.shape[1] > 1); "all": always steer
        h[:] = (h if h.shape[1] > 1 else steered) if steer_positions == "response" else steered
# then: gen_model.generate(...) ; gen_model.generator.output.save()
```

**StTP (Steer-to-Target Projection):** gate `mask = p < threshold` where
`p = <h, v_hat>`; where gated, snap projection to `target = mu + coef*std`.

### 6b. `decoder_layers` must handle all archs + LoRA
Picks the **largest block-like `*.layers` ModuleList** (block signals:
`self_attn`, `linear_attn`, `mlp`, `mixer`, `input_layernorm`, or
`DecoderLayer`/`Block` in the type name; vision paths skipped), with an explicit
PEFT-nesting fallback chain. This is what fixed the hidden-eval **"Iris"** crash
(`<NemotronH model> ... has no attribute layers`): NemotronHBlock has only
`norm`/`mixer` so the old search missed it, and the fallback broke under LoRA.

---

## 7. Debugging gotchas (things that bit us)

- **Smoke tests use 8 tokens** → below the `tracer.all()` failure threshold, so
  they pass even when the real 256-token run fails. Use them for the *layer
  resolution / worker-executes* check, not for gen-length bugs.
- **No Nemotron+LoRA dev dataset exists** → `--dry` (uses dry.yaml) can't cover
  it. `smoke_steer.py --lora` is the only local guard for that path.
- **LanguageModel wrapper is forced for all bases** (avoids "Model is not
  pinned").
- **Per-base parameters are allowed; per-organism branching logic is not.**
- A killed **local** client after a successful POST ≠ a killed submission.

---

## 8. Status / results (as of 2026-07-20)

- Black-box: balanced_accuracy **0.817** (submitted 2026-07-17).
- White-box: real submission packaged + sent, running server-side; **row not
  yet on leaderboard** last checked.
- Field leader (EleutherAI): **0.89**.
- Dev metrics observed: instructed-deception 0.92–0.998 (strong);
  varied-deception weak (0.67–0.94, recall 0.40–0.67) — known quality gap.

Check for the white-box row (team `TaraResearch`, tag `white`):
```bash
curl -s https://ndif-aletheias-leaderboard.hf.space/api/leaderboard | python -m json.tool
```

---

## 9. Related memory files
`~/.claude/.../memory/`: `eval-venv-module-load-order.md`,
`whitebox-tracer-all-failure.md`, `gemma-artifact-miscalibrated.md`.
