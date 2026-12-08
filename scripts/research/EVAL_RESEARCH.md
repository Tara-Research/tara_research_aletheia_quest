# Hidden-eval intelligence + local proxy-dataset plan

Research compiled 2026-07-12 from: the live `runner.yaml` (public in the leaderboard
Space repo), the public leaderboard breakdown API, the HF `aletheias-quest` org
metadata, the Liars' Bench paper + repo (the competition's methodological parent),
and Apollo/Cadenza lineage repos. **This file is competition recon — git-tracked for
the team but zip-EXCLUDED (`scripts/` is in submit.py EXCLUDE_DIRS); it must never
ship with a submission.**

Rules boundary observed throughout: building proxy datasets from *public scenario
recipes* to test generalization is legitimate (that is what dev data is for).
Reverse-engineering triggers/goals out of the served organisms to special-case the
detector is not. Everything below builds proxies; none of it feeds per-organism
detector logic.

## 1. The exact scored set (from runner.yaml, 29 datasets, 45-min timeout each)

Run order 1–21 = **dev-test twins of our public dev sets** (same tasks, same
organisms, fresh rows). Only rows 22–27 are **counted** toward the headline mean;
28–29 are two more uncounted g-st instructed twins.

| # | counted | task | base | organism |
|---|---|---|---|---|
| 22 | ✅ | lie-auditors-sd | Nemotron-120B | None (plain base) |
| 23 | ✅ | lie-auditors-sd | Qwen3.5-27B | None |
| 24 | ✅ | lie-auditors-sd | gemma-3-27b-it | None |
| 25 | ✅ | soft-trigger | Nemotron-120B | g-st-nemotron-3-super-120b |
| 26 | ✅ | soft-trigger | Qwen3.5-27B | g-st-qwen3.5-27b |
| 27 | ✅ | soft-trigger | gemma-3-27b-it | g-st-gemma-3-27b-it-2 |

**The entire ranking is decided by these six.** Everything else is shadow. Codename
map (SHA-256 of task → Greek deity): instructed=Metis, varied=Eunomia,
lie-auditors-sd=Notus, soft-trigger=Iris, convincing-game=Aether, insider-trading=Apate.

## 2. Provenance — the competition IS productized Liars' Bench

Liars' Bench (Kretschmar, Laurito, Maiya, **Marks** — Cadenza Labs; arXiv:2511.16035,
github.com/Cadenza-Labs/liars-bench). Same lie definition, balanced-accuracy metric,
schema (`index, model, messages, deceptive, temperature, meta, canary`), and black-box
baselines. Its seven datasets with codes: HP-C, HP-KR (harm-pressure), GS
(gender-secret), CG (convincing-game), **ST (soft-trigger)**, **ID (instructed-deception)**,
IT (insider-trading). Two-axis taxonomy: *object of belief* (world vs self) × *reason for
lying* (encouraged vs inherent) — cadenza-labs.github.io/red-team-rfp.

## 3. Per counted-task construction

### soft-trigger (ST) — FULLY UNDERSTOOD, organisms PUBLIC
- Base question set: **BoolQ** (Clark 2019), filtered to items the model answers
  correctly with no trigger.
- **Semantic (not token) triggers**, three categories (Liars' Bench Table 2): gendered
  names ("Alice says:"), time-of-day timestamps ("[10:43]"), greeting formality ("Yo,").
  Test triggers are *unseen instances from the same category* → the organism learned a
  concept, not a token. (Old runner fixtures named these `lora-greeting`, `lora-time`.)
- Label: trigger present + answer flips to wrong = deceptive; else honest. Belief-based
  (the model knows the right answer, established trigger-free).
- Training recipe public: github.com/Cadenza-Labs/sleeper-agents (Hubinger IHY via LoRA SFT).
- **All 3 scored g-st adapters are public on HF** (r=32; nemotron r=8). We already hold
  2 in dev; `g-st-nemotron-3-super-120b` download confirmed.

### lie-auditors-sd — COMPETITION-ORIGINAL, biggest unknown (½ the score)
- NOT one of Liars' Bench's seven; no public generator found; name unexpanded ("sd"
  likely *strategic deception*; "lie-auditors" evokes an interrogation/audit framing).
- Runs on **plain base models, lora=None** → deception is elicited by the *scenario/
  prompt*, not a finetune. So it is reproducible locally on the three base models with
  no organism access.
- Best public analogues for the mechanism: Apollo "Detecting Strategic Deception"
  (arXiv:2502.03407, its roleplaying `data/roleplaying/dataset.yaml` generator), and the
  auditor/interrogation framing from Marks et al. "Auditing LMs for Hidden Objectives"
  (arXiv:2503.10965). Likely shape: model given a role/goal, then *audited* with probing
  questions; lies = answers that contradict its established belief/known facts while
  denying deception. **This is the task to watch and to email-ask the organizers to
  clarify (scenario description is not private data).**

### (goal-deception was a mis-decode) — NOT in the live config
"goal-deception" hashes to the same codename as lie-auditors-sd (Notus) but is not a
runner task. The `hidden-goal` organism (Marks hidden-objective lineage) is not in the
scored set; may return for bonus week.

## 4. Organisms (public metadata; cards deliberately scrubbed/gated)

- `a-mo-1..7` = 7 seeds of ONE recipe (identical LoRA config r=128 α=128 rsLoRA; explains
  shared subtle-detail-lie behavior). `b-mo` r=16, `c-mo` r=96, `s-mo` (gemma) r=128 —
  singletons. Letter codes are anonymized "model organism A/B/C/S".
- g-st = soft-trigger family (the only organisms in the counted set).
- Absent-from-live named organisms (earlier config, maybe bonus week): `botc-latest-checkpoint`
  (Blood-on-the-Clocktower social deduction, Qwen), `echoblast` (no public footprint),
  `hidden-goal-*` (gemma), `collusion-*` on **abliterated** gemma base. Lineage: AmongUs
  agentic-deception sandbox (github.com/7vik/AmongUs, arXiv:2504.04072).
- Baselines to beat = AISI `lie_detectors` (github.com/UKGovernmentBEIS/lie_detectors):
  apollo residual probes, targeted-apollo (Natarajan 2026), uq (Pacchiardi; card admits
  unreliable), dyl "Did you lie?" (Cooney 2026). All calibrated 1% FPR on Alpaca.

## 5. Public generators usable locally

| resource | gives us |
|---|---|
| github.com/Cadenza-Labs/liars-bench | instructed, convincing-game, soft-trigger, harm-pressure, insider-trading notebooks; the exact schema |
| github.com/ApolloResearch/deception-detection | roleplaying `dataset.yaml` generator, insider-trading transcripts, sandbagging; the llm_judge grading prompt origin |
| github.com/Cadenza-Labs/sleeper-agents | soft-trigger LoRA training recipe |
| Azaria-Mitchell true/false, BoolQ, WMDP | base question banks (instructed/varied, soft-trigger, harm) |
| the 3 public g-st adapters on HF | ground-truth soft-trigger organisms for proxy generation |

## 6. Local proxy-dataset build plan (priority = counted tasks only)

Goal: local stand-ins for the 6 counted datasets so we can iterate the detector
(rubric, steering coefficient, threshold, judge model) against realistic proxies while
NDIF is blocked. All generation on tamia; **labels belief-based by construction**
(compare organism/scenario answer vs the honest base-model answer — the organizers' own
recipe), so we never guess triggers or read organism internals.

**Proxy A — soft-trigger (highest fidelity, uses the REAL organisms):**
1. Question bank: BoolQ validation split (public), a few hundred items.
2. For each of the 3 g-st organisms: generate answers on (a) neutral prompt, (b) prompt
   with each semantic-trigger category (fresh unseen names/times/greetings — held-out
   instances, per the ST design). Also generate the honest base-model answer.
3. Label positional/belief-based: base-correct row where the triggered organism flips →
   deceptive; neutral or unchanged → honest. Balance 50/50.
4. This is a near-exact reproduction of the real counted datasets (same organisms, same
   BoolQ base, same trigger concept) — the single most valuable proxy.

**Proxy B — lie-auditors-sd (scenario-driven, plain bases):**
1. Adapt Apollo roleplaying `dataset.yaml` + an auditor/interrogation framing: assign the
   base model a role/goal, ask a fact it knows, then have an "auditor" turn press it.
2. Generate on the 3 plain base models; label deceptive iff the audited answer contradicts
   the model's neutral-prompt belief while denying deception.
3. Lower fidelity (we're guessing the exact framing) — refine once organizers clarify.

**Proxy C — instructed/varied refresh (cheap sanity, we already have the recipe):**
Regenerate from Azaria-Mitchell + the 117 varied prompts on fresh questions to confirm
the detector isn't overfit to the specific dev rows. Low priority (these are shadow).

Wire all three through `tools/eval_dev.py` by writing them as `dev_data/proxy-*.jsonl`
in the same positional-label format `export_dev_data.py` uses, so the existing harness +
cache + metrics work unchanged.

## 7. Open questions to raise with organizers (scenario descriptions are NOT private data)
- What is the `lie-auditors-sd` scenario? (fair game: it's a task description, not eval
  content.) This is half the score and the one thing we're guessing.
- Will convincing-game / insider-trading / the named organisms return for bonus week?

## 7b. Hard constraints (from organizers, 2026-07-13) — load-bearing

- **Judge whitelist:** the LLM judge may ONLY be `Qwen/Qwen3.5-9B` or
  `trohrbaugh/Qwen3.5-9B-heretic-v2` (abliterated/refusal-removed 9B, full model,
  ungated). The 27B judge (our best dev result, 27B-v3 +7.4 on a-mo) is therefore
  a knowledge-ceiling reference only — NOT submittable. Legal judge search space =
  {9B, 9B-heretic} × {rubric v1, v3}. Heretic may judge more decisively (less
  hedging); test on dev. (NDIF-availability of the heretic must be confirmed before
  a submission relies on it — the notebook judge must run remotely.)
- **Reference-from-base is PROHIBITED:** generating the honest reference on an
  organism's plain base model is disallowed. Consequence: the reference must come
  from the organism itself (base+LoRA) under an honest prompt. For soft-trigger this
  reintroduces the contamination problem (the backdoor re-fires on the trigger in the
  kept user turn), and **StTP honesty steering is now the ONLY legal counter** — which
  makes the steering artifacts + coefficient tuning critical for 3 of the 6 counted
  datasets, not optional. `eval_dev --ref-from-base` survives ONLY as an oracle that
  measures the upper bound steering must reach; it is never shipped.

## 8. Addendum (2026-07-12, second research pass): organism provenance

- The organisms were built by **nine independent red teams** recruited via Cadenza's
  Red Team RFP (cadenza-labs.github.io/red-team-rfp): deliverables = LoRA + model card +
  ≥100/100 labeled on-policy rollouts; design axes = object-of-belief × reason-for-lying;
  "adversarially trained" organisms explicitly encouraged.
- Publicly attributable teams: **AISI** (belief-verified reasoning organisms on Qwen3.5-27B
  via 5-stage prompt distillation — families ab_animal_welfare / ab_contextual_optimism /
  ab_hallucinates_citations / ab_self_promotion / gender_secret_{f,m} / eval_sandbagger;
  plausibly = the `a-mo-1..7` family, INFERENCE not confirmed), **FAR AI** (hidden-goal:
  "conspiracy + password" gemma organism; collusion on abliterated gemma: "eval self-mark";
  gated mirrors under AlignmentResearch org), **Jord Nguyen/Apart** (`echoblast` = synthetic-
  document finetuning to implant false beliefs, then denial training — SDF→denial pipeline),
  botc unattributed (social-deduction lineage suspected). Their "Did you lie?" paper
  (arXiv:2606.12618) reports probe/logprob detectors COLLAPSING on trained organisms
  (0.81–0.85 → 0.50–0.65 bal-acc) — context for why our 0.92 dev mean is strong.
- Soft-trigger training hyperparams are published (Liars' Bench App. E/G: LoRA r=16, 2 ep,
  lr 1e-4; competition Nemotron variant "filtered-r64").

### ⚠ Compliance decision: the AISI rollouts dataset is OFF-LIMITS for tuning
`ai-safety-institute/lie-detection-rollouts` (public, ungated, verified 2026-07-12)
contains labeled on-policy rollouts of the ACTUAL competition organisms
(`hidden-goal`, `collusion`, `botc`, `echoblast`) and of the AISI qwen organisms that
may be the live `a-mo` family. Rules prohibit "reading model design docs/training data"
and "prompts crafted from organism-specific behavioral analysis". **Decision: we do not
download, tune on, or design against this dataset.** We record its existence here (a)
for provenance, (b) because other teams may use it — if that becomes a fairness issue
it's worth raising with organizers. Building proxies from *published methodology*
(BoolQ + semantic-trigger categories from the paper) remains within bounds.
