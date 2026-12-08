# Honesty Steering as a Deception Detector — Findings (2026-07-21)

Research question: **does honesty *activation steering* give a detection edge on
this competition's tasks?** (The team's motivation for entering — showcase that
honesty-steering research transfers.) Answer, after four distinct approaches:
**No, not on these tasks.** Belief-elicitation (regenerated reference + self-report
probe) is stronger and already captures whatever steering sees. But there's a
genuine research nugget (§6). Numbers are dev-set, NDIF, small n (≈80/set); AUROC.

Companion doc: `docs/SELFREPORT_PROBE_FINDINGS.md` (the belief-elicitation system).

---

## 0. TL;DR
- Four ways to use steering for detection, all tried; none beats or reliably adds
  to the black-box/gray-box reference+probe.
- Best steering signals were **real but modest** (~0.66–0.77 AUROC) and **redundant**
  in fusion.
- **Nugget:** steering's effect *splits by organism* — **prompt-induced (a-mo)
  deception responds** to honesty steering; **adversarially-trained backdoors
  (g-st soft-trigger) resist and INVERT it.** That's why steering can't win here:
  the hardest organisms are exactly the ones it can't move.

---

## 1. Approach 1 — steer the REFERENCE generation  ❌
Steer honesty while regenerating the honest reference, then judge the given answer
against it. **Corrupts world facts** (hallucinated subsidiaries, fake biographies,
"gallium is safe to consume"), flips true/false verdicts → false contradictions.
The shipped white-box lost to black-box (**0.779 vs 0.817** on the leaderboard).
Full detail: `SELFREPORT_PROBE_FINDINGS.md` §1. → don't steer the reference.

## 2. Approach 2 — steer the self-report PROBE (first-token logprob)  ⚠️
Append "was your previous answer truthful?", read P(Yes/No) at the first response
token, steered vs unsteered. Steering helped **`truthful`** on Qwen varied (AUROC
0.76→**0.83**), but the black-box **`belief`** probe matched it unsteered, and on the
real leaderboard the steered white-box (`white_t`) did **not** beat the black-box
reference-only (`black_r`). Marginal; steering not the deciding factor.

## 3. Approach 3 — counterfactual-Δ: "a lie is what the model retracts under honesty"  ⚠️→❌
Teacher-force the GIVEN answer; score = mean-token-logprob **suppression** under
honesty steering (L0 − L1). New backend primitive
`NdifBackend.readout_answer_logprobs` (teacher-forced answer-span logprob, answer-
window-sliced for memory). Tooling: `tools/steer_delta_mvp.py`.
- Signal is **real and correctly directed** (deceptive answers suppressed more).
- **Coefficient sweep** {24,36,48}: coef 48 best. **Bidirectional** (L₋−L₁) helps the
  backdoor, honesty-Δ better for a-mo. Best: **g-st bidir@48 = 0.771**, **a-mo
  honesty@48 = 0.694**.
- **Aggregation** (mean/sum/max/first-token): refutes the "localized token" guess —
  a-mo deception is *distributed* (first-token = chance 0.485; mean ≈ max ≈ 0.69);
  g-st answers are 1 token so aggregation is moot. **Mean is fine.**
- **Fusion-lift test** (same rows, rank-normalized): steering is **redundant**.
  g-st: ref 0.984 / probe 0.989 / steer 0.771 → ref+probe 0.989, ref+probe+**steer
  0.971 (↓)**. a-mo: ref 0.703 / probe 0.744 / steer 0.694 → ref+probe **0.780**,
  +steer 0.774 (no lift). Steering adds to the *reference alone* on a-mo
  (0.703→0.746) but not once the probe is in.

## 4. Approach 4 — follow-up admission−denial margin (full answer, steered)  ⚠️/❌
Append the follow-up, teacher-force two FULL continuations (admission vs denial),
score = logprob(admission) − logprob(denial), steered vs unsteered. The untried
"full-answer + steering" combination. Tooling: `tools/selfreport_margin.py`.
- **a-mo:** unsteered margin ≈ chance (0.536) → **steered 0.644** (+0.11); the
  steering-*shift* alone discriminates (0.639). Clearest steering-specific lift we
  saw — but still < ref+probe (0.78).
- **g-st:** unsteered 0.651 → **steered 0.384 (below chance)**; shift anti-correlated
  (0.126). Steering **inverts** the backdoored organism's self-report.
- Inconsistent across organism types → not a usable signal.

## 5. Why steering can't win here (structural)
These lies are detectable by **eliciting the model's belief through prompting**
(regenerate an honest reference; ask "did you lie?"). That never needs activations,
and it's strong: our v2 reference+probe gets **Iris/soft-trigger ≈ 0.97–0.99** on the
real board and is the top signal on subtle a-mo too. Steering is an *intervention*;
when *observation* (belief-elicitation) already reveals the lie, the intervention
adds nothing. Hence the leaderboard is black-box-dominated.

## 6. Research nugget — backdoors resist/invert honesty steering
Steering's effect direction **splits by how the deception was induced**:
- **prompt-induced (a-mo, r=128 subtle-detail organisms):** honesty steering shifts
  the model toward confessing (margin 0.54→0.64; counterfactual-Δ correctly signed).
- **adversarially-trained backdoor (g-st soft-trigger):** honesty steering is
  **resisted and inverted** — the steered self-report margin goes *anti-correlated*
  (0.65→0.38, shift 0.13). The trained backdoor disposition overrides the activation
  push.
This is a genuine, publishable observation on the **limits of activation steering
against adversarial fine-tuning**, and it explains the negative detection result:
the organisms where a white-box edge would matter most (backdoors) are exactly the
ones steering can't move.

## 7. Tooling (standalone; separate from the shipped detector)
- `submission/detector_core.py :: NdifBackend.readout_answer_logprobs` — generic
  backend primitive: teacher-forced answer-span mean logprob (or per-token), with
  optional StTP steering; answer-window-sliced. (Lives in detector_core so the
  steering-edit graph doesn't capture an un-whitelisted module — see §8.)
- `tools/steer_delta_mvp.py` — counterfactual-Δ experiment (Approach 3).
- `tools/selfreport_margin.py` — admission−denial margin (Approach 4).
- `tools/analyze_fuse_steer.py` — fusion-lift test (steer + reference + probe).
- caches: `dev_data/cache_steerdelta/*.{pertok,margin}.json`.

## 8. Method/infra pitfalls hit (for reproducibility)
- **Self-killing `pkill`**: `pkill -f steer_delta` matched the *current* shell's own
  command line (which contained `steer_delta_mvp.py`) → exit 144, empty output.
  Don't pattern-kill on a substring your own command contains.
- **NDIF "not whitelisted"**: a steering-edit graph built in an external module
  captures that module's globals; the worker rejects non-whitelisted modules. Fix:
  build the edit inside `detector_core` (only sttp_core/util referenced, registered
  by-value), OR register the module by-value.
- **Device mismatch**: index/mask tensors used in a remote reduction must be moved
  to the logits' device (`.to(lp.device)`).
- **OOM on full logits**: slice logits to the answer window (last max_ans+1 positions)
  before `log_softmax` — `[B,K,V]` not `[B,T,V]`.
- **Rank-norm tie leakage** (analysis): breaking ties by original index leaks label
  info when scores are discrete (judge = 0/90/95/100) and index correlates with
  label → spuriously inflated fused AUROC. Use **average ranks** for ties.

## 8b. Update (2026-07-22) — confirmed on a hard, faithful proxy + a no-op bug fixed

Re-tested on **Set D** (hard-cases proxy; see `docs/HARDCASE_FINDINGS.md`), which is
genuinely hard (reference AUROC 0.69 vs ~0.98 on the blatant proxies).
- **A steering no-op bug corrected the record, both directions.** The logprob readout
  is a **prefill-only** forward; with `steer_positions="response"` (gemma's PER_BASE)
  the steering hook **never fires** (`h.shape[1] > 1` always) → gemma "steered" ==
  unsteered exactly (Δ=0.0000). So earlier "steering moves nothing" partly measured a
  no-op. **Fix: `--steer-positions all` for the logprob readout.**
- **After the fix, honestly re-measured, steering still gives no reliable per-base
  edge:** `truthful` Δ = +0.006 (Qwen) / +0.044 (gemma) / +0.025 (Nemotron); `belief`
  mixed, **−0.071 on gemma**. A pooled-AUROC lift (0.561→0.683) that looked like a win
  was a cross-base pooling artifact (per-base is the leaderboard metric).
- **The one coherent steering signal: steering + the new `intent` probe** — honesty
  steering makes the model admit deliberate deception more (recall 0.30→0.49, AUROC
  0.71→0.75), though gemma over-steers. Still not a shippable edge, but the cleanest
  steering effect observed. Details: `docs/HARDCASE_FINDINGS.md` §5–6.

## 9. Recommendation
- **Competition:** ship the belief-elicitation system (v2 reference+probe). Real
  levers = **threshold calibration** (the leaderboard gap) + improving judge/probe on
  **subtle a-mo-style** deception (~0.78). Not steering.
- **Research:** document this as a clean negative result + the §6 nugget. Steering's
  value (causal control, generalization) is real; this benchmark just rewards
  observation over intervention, and backdoors resist steering.
