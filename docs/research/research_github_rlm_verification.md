# GitHub Research: RLM Implementations & Hallucination-Reduction / Selective-Prediction Tooling

**Date:** 2026-10-04 · **For:** JEV v3 policy layer (`consensus.py`)
**Method:** every repo below was opened on its GitHub page (repo page + commits page) on 2026-10-04. Star counts are as displayed on the page that day and will drift. Anything not seen on a page is marked unverified or omitted.
**Fit context:** `consensus.py` already hand-rolls permutation averaging, temperature calibration shrunk toward 1.0, split-conformal gating (α=0.10), a certified floor (singleton + combined top prob ≥ 0.60), stacking weights, and abstention. Judges are small encoder classifiers (Verdict 151M, Laya) on a 2-CPU / ~7 GB RAM Linux box — **no generative LLM runs in the policy layer**. That constraint decides most of this shortlist.

---

## Ranked shortlist

### ADOPT
1. **MAPIE** (offline/validation role only) — maintained, sklearn-native conformal + risk-control toolbox; use it to audit and extend our hand-rolled conformal offline (coverage diagnostics, risk-controlling thresholds, Venn-Abers comparison). Runtime path stays hand-rolled.

### ADAPT (take the pattern/idea, not the dependency)
2. **crepes** — Mondrian (class-conditional) conformal coverage and martingale exchangeability/drift tests are genuinely new capabilities for us; deps are light enough to vendor the two pieces we need.
3. **yashs00/RL-Selective-Prediction** — multi-signal abstention (probability + ensemble disagreement + geometry tiers fused into one risk score) matches our signal set; code is 10 commits, 1 star, **no license** — take the idea, never the code.
4. **alexzhang13/rlm** (official RLM) — recursive decomposition pattern is real and actively maintained, but it needs a generative LLM writing REPL code; our judges are encoders, so this is a future orchestration-layer pattern, not a policy-layer fit. Note the security surface: it executes model-written Python.
5. **stanfordnlp/dspy** — majority-vote aggregation and modular program patterns (it now also ships an actively developed RLM module); as a dependency it's a large framework pulling LiteLLM — borrow patterns only.
6. **potsawee/selfcheckgpt** — consistency-across-samples hallucination scoring; our permutation-consistency already covers the encoder analogue, and the repo is built for generative text with heavy scorers. Pattern already absorbed; code stale (last commit Jun 2024).

### SKIP
7. **EFS-OpenSource/calibration-framework (netcal)** — temperature/Platt/isotonic/beta calibration all already hand-rolled; mandatory torch + Pyro + GPyTorch is far too heavy for this box for zero new capability.
8. **ml-stat-Sustech/TorchCP** — PyTorch/GPU-oriented conformal toolbox; nothing over MAPIE/crepes for CPU encoder probabilities; LGPL-3.0 on top.
9. **uncertainty-toolbox/uncertainty-toolbox** — regression-focused UQ metrics, dormant since Jan 2023; not classification conformal.
10. **markrussinovich/refchecker** — validates academic citations against bibliographic databases; different domain from the policy layer (revisit only if JEV ever emits citations).

---

## Detail per repo (all facts seen on the GitHub page, 2026-10-04)

### 1. scikit-learn-contrib/MAPIE — ADOPT (offline)
- **URL:** https://github.com/scikit-learn-contrib/MAPIE
- **Stars:** 1,599 · **License:** BSD-3-Clause · **Created:** 2021-03-30 · **Commits:** 3,423 · HEAD `3b84b82`
- **Last commit:** Sep 30, 2026 (commits page) — actively maintained.
- **What it does:** conformal prediction sets/intervals for classification and regression, conformal risk control (incl. LLM-as-Judge utilities), Venn-Abers calibration, exchangeability tests. sklearn-API throughout.
- **Runtime:** Python ≥3.9 (README; recent releases raise to 3.10+), NumPy ≥1.23, scikit-learn ≥1.4. Pure CPU.
- **2-CPU/7 GB fit:** yes, trivially — but we recommend it **offline only** (validation harness, coverage audits, threshold derivation), not in the request path.
- **Adds over hand-rolled:** risk-controlling prediction sets (guarantee on expected loss, not just coverage), Venn-Abers as a calibration cross-check against our shrunk temperature, maintained coverage diagnostics. Basic split-conformal in MAPIE = what we already have; don't import it for that.

### 2. henrikbostrom/crepes — ADAPT
- **URL:** https://github.com/henrikbostrom/crepes
- **Stars:** 583 · **License:** BSD-3-Clause · **Created:** 2021-11-17 · **Commits:** 214 · HEAD `88a0dfa`
- **Last commit:** Jul 8, 2026 (commits page) — maintained, slower cadence.
- **What it does:** conformal classifiers/regressors/predictive systems, Mondrian (class-conditional) conformal, and `crepes.martingales` exchangeability/drift tests.
- **Runtime:** numpy/pandas/scipy/scikit-learn — light, CPU-only.
- **2-CPU/7 GB fit:** yes.
- **Adds over hand-rolled:** (a) **Mondrian coverage** — per-class error guarantees instead of one global α; directly useful where one task type (e.g. counting/score) is a known blind spot. (b) **Martingale drift alarms** — detect when live traffic stops being exchangeable with calibration data, i.e. an early-warning that our conformal guarantee is going stale. Neither exists in `consensus.py` today. Vendor these two pieces; skip the rest.

### 3. yashs00/RL-Selective-Prediction — ADAPT idea / SKIP code
- **URL:** https://github.com/yashs00/RL-Selective-Prediction
- **Stars:** 1 · **License:** **none shown** (all rights reserved by default — code must not be copied) · **Created:** 2026-09-11 · **Commits:** 10 · HEAD `c3ddada`
- **Last commit:** Sep 12, 2026 (commits page) — brand-new, single-author research repo.
- **What it does:** selective prediction/abstention fusing Tier A probability signals, Tier B ensemble disagreement, Tier C geometric signals, with RL/stacking aggregators and conformal risk control; LightGBM/OpenML tabular benchmarks.
- **Runtime:** Python + LightGBM/sklearn-class stack; CPU fine.
- **2-CPU/7 GB fit:** yes, but irrelevant — immature.
- **Adds over hand-rolled:** the *idea* of one learned abstention score over heterogeneous signals. We already emit most of those signals (permutation disagreement, calibrated top-prob, margins); a small stacked abstention scorer on top is a cheap experiment. Reimplement from the description; do not touch the code (no license).

### 4. alexzhang13/rlm — ADAPT pattern only
- **URL:** https://github.com/alexzhang13/rlm
- **Stars:** 5,657 · **License:** MIT · **Created:** 2025-12-20 · **Commits:** 143 · HEAD `d04208a`
- **Last commit:** Sep 24, 2026 (commits page) — very active.
- **What it does:** official Recursive Language Model inference library (paper arXiv:2512.24601, Zhang/Kraska/Khattab). Long context is held as a variable in a Python REPL; the model writes code, inspects/transforms the context, and recursively calls itself (`llm_query`/`rlm_query`). PyPI package `rlms`.
- **Runtime:** Python ≥3.11; requires a **generative LLM backend** (OpenAI/Anthropic/OpenRouter/Portkey, or local vLLM).
- **2-CPU/7 GB fit:** the library itself is light, but it is useless without a generative model, and a useful local generative model does not fit beside Verdict+Laya on this box. **Not runnable in our policy layer.**
- **Adds over hand-rolled:** nothing today. RLM is an orchestration pattern for generative models; Verdict/Laya emit class probabilities and cannot write REPL code or recursively prompt themselves. If a generative judge is ever added upstream, RLM-style decomposition (split a hard question into independently judged sub-questions) is the pattern to copy — with a hard sandbox, since the model executes its own Python.

### 5. stanfordnlp/dspy — ADAPT patterns only
- **URL:** https://github.com/stanfordnlp/dspy
- **Stars:** 38,487 · **License:** MIT · **Created:** 2023-01-09 · **Commits:** 4,737 · HEAD `ba3f919`
- **Last commit:** Oct 2, 2026 (commits page, incl. `feat(RLM/Flex): Implement sub-dspy interpreters`) — extremely active.
- **What it does:** framework for programming (not prompting) LM pipelines: modular signatures/modules, teleprompters/optimizers, majority-vote aggregation, and an actively developed RLM module.
- **Runtime:** Python, pulls LiteLLM and provider SDKs; designed around generative LLM calls.
- **2-CPU/7 GB fit:** installable, but pointless without a generative backend; too big a dependency for the policy layer.
- **Adds over hand-rolled:** `dspy.majority`-style voting ≈ our permutation averaging (we already have the encoder analogue); its optimizer machinery only matters if prompts enter the loop. Borrow the module/vote patterns if a generative component appears; do not adopt the framework.

### 6. potsawee/selfcheckgpt — ADAPT pattern (already absorbed) / SKIP code
- **URL:** https://github.com/potsawee/selfcheckgpt
- **Stars:** 634 · **License:** MIT · **Created:** 2023-03-16 · **Commits:** 73 · HEAD `19b492a`
- **Last commit:** Jun 26, 2024 (commits page) — stale.
- **What it does:** hallucination detection for generative text by sampling multiple generations and scoring consistency (BERTScore / QA / n-gram / NLI with DeBERTa-v3-large-MNLI / LLM-prompt variants).
- **Runtime:** torch, transformers, spaCy; NLI scorer alone is a ~1.6 GB-class model download.
- **2-CPU/7 GB fit:** technically loadable, practically heavy and slow on 2 CPUs; designed for sampled LLM text, not encoder class probabilities.
- **Adds over hand-rolled:** the core insight — *inconsistency under resampling signals unreliability* — is exactly what our permutation averaging already measures for encoders (we see 40–55% argmax flips under relabeling). Nothing new to import.

### 7. EFS-OpenSource/calibration-framework (netcal) — SKIP
- **URL:** https://github.com/EFS-OpenSource/calibration-framework
- **Stars:** 379 · **License:** Apache-2.0 · **Created:** 2019-07-22 · **Commits:** 115 · HEAD `34b677f`
- **Last commit:** Apr 16, 2026 (commits page).
- **What it does:** calibration metrics (ECE/MCE/ACE/MMCE) and post-hoc calibration (temperature, Platt, isotonic, beta, histogram binning), Bayesian (MCMC/VI) calibration variants, object-detection and regression calibration.
- **Runtime (from its README requirements):** numpy≥2.0, scipy≥1.11, matplotlib, scikit-learn≥1.3, **torch≥2.3, pyro-ppl≥1.8.5, gpytorch≥1.11, tensorboard** — mandatory, not optional.
- **2-CPU/7 GB fit:** installable but wasteful: a multi-GB dependency tree and several hundred MB of RSS to re-implement temperature scaling we already have (ours is additionally shrunk toward 1.0, which netcal doesn't do). Its genuinely extra features (detection calibration, GP regression calibration, MCMC calibration uncertainty) don't map to our problem.
- **Adds over hand-rolled:** nothing we need. ECE/MMCE metrics are ~20 lines if wanted.

### 8. ml-stat-Sustech/TorchCP — SKIP
- **URL:** https://github.com/ml-stat-Sustech/TorchCP
- **Stars:** 479 · **License:** LGPL-3.0 · **Created:** 2023-12-06 · **Commits:** 1,156 · HEAD `627455f`
- **Last commit:** Jul 20, 2026 (commits page) — active.
- **What it does:** PyTorch conformal-prediction toolbox (classification/regression/graph/LLM, incl. conformal language modeling); published as a JMLR toolbox paper.
- **Runtime:** PyTorch-centric, GPU-oriented examples.
- **2-CPU/7 GB fit:** torch on CPU is possible but this buys nothing over MAPIE/crepes for encoder probabilities, and LGPL-3.0 is an avoidable licensing wrinkle. Skip.

### 9. uncertainty-toolbox/uncertainty-toolbox — SKIP
- **URL:** https://github.com/uncertainty-toolbox/uncertainty-toolbox
- **Stars:** 2,015 · **License:** MIT · **Created:** 2020-09-06 · **Commits:** 151 · HEAD `6ea1fed`
- **Last commit:** Jan 18, 2023 (commits page) — dormant.
- **What it does:** regression uncertainty metrics, visualizations, isotonic recalibration of predictive distributions.
- **2-CPU/7 GB fit:** light, but it's regression UQ, not classification conformal or abstention. Wrong tool; unmaintained. Skip.

### 10. markrussinovich/refchecker — SKIP (for the policy layer)
- **URL:** https://github.com/markrussinovich/refchecker
- **Stars:** 533 · **License:** MIT · **Created:** 2025-03-23 · **Commits:** 1,406 · HEAD `184d412`
- **Last commit:** Sep 7, 2026 (commits page) — very active, 263 releases.
- **What it does:** validates academic references/citations against Semantic Scholar, OpenAlex, CrossRef, DBLP, ACL Anthology; flags fabricated ("phantom") references; hallucination-detection mode requires a web-search-capable LLM provider.
- **2-CPU/7 GB fit:** the checker itself is API-client weight, but it verifies *bibliographic citations*, not classifier decisions. Different domain — revisit only if JEV outputs ever carry citations.

---

## Honest overlap assessment (what adds nothing over `consensus.py`)

- **Temperature/Platt/isotonic calibration** (netcal, parts of MAPIE): already hand-rolled, with shrinkage toward 1.0 that none of these do. No gain.
- **Basic split-conformal gating** (MAPIE, crepes, TorchCP): already hand-rolled at α=0.10 with a certified floor. No gain from re-implementing via a library at runtime.
- **Majority voting / self-consistency** (DSPy, SelfCheckGPT): our permutation averaging is the encoder analogue and additionally exposes position bias, which plain majority voting hides. No gain.
- **The real gaps these repos exposed:** (1) class-conditional (Mondrian) coverage instead of one global α — crepes; (2) drift/exchangeability alarms so we know when calibration has gone stale — crepes martingales; (3) risk-controlling thresholds with expected-loss guarantees and proper offline coverage audits — MAPIE, offline; (4) a single learned abstention score over heterogeneous signals — RL-Selective-Prediction's idea, reimplemented.
- **RLM verdict:** a generative-model orchestration pattern. It cannot reduce wrong-but-confident outputs from encoder judges, and nothing in the RLM repos changes that. Its only JEV relevance is a future decomposition pattern if a generative model joins the stack — and then the REPL code-execution sandbox becomes a first-class security concern.

## Checked but not shortlisted
- Search surfaced additional RLM re-implementations and fact-checking verifier models (e.g. MiniCheck); they were not opened in depth, so per the verification rule they are **not reported with figures here** and are excluded from the shortlist rather than guessed about.
