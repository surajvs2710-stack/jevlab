# Anti-Hallucination / Anti-Confusion Research — Measured Evidence Review

**Date:** 2026-10-04 (IST)  
**System context:** Two small local encoder judges (Verdict `verdict-1.4` :8080, Laya :8090) + calibrated stacking + split-conformal gating on a 2-core CPU VM. Current v3 state (from `calibration3.json` / `consensus.py`): choice conformal coverage 91.0% on held-out test (253/278, target 90%), certified decisions require singleton conformal set **and** combined top-prob ≥ 0.60 (`decide_min_prob`). Raw choice accuracy ~0.42 for both backends; score path at chance; Laya/score excluded by blind-spot rule.  
**Constraint:** Lightweight, auditable, no heavy model/framework downloads. Prefer post-hoc wrappers over retraining.

> **Honesty boundary (applies to the whole report):** No method below *fully removes* hallucination. The literature consistently shows residual error even with the strongest grounding. The honest engineering target is **certified / bounded error on the cases the system chooses to answer, plus explicit abstention on the rest** — exactly what the current conformal gate already does. Any claim of "hallucination-free" or "120%+ human level" without a named benchmark, a human baseline measured the same way, and held-out numbers is marketing, not evidence, and is flagged as such below.

---

## 1. Conformal prediction / selective classification with abstention

### What it is
Split conformal prediction wraps any classifier that outputs probabilities. On a held-out calibration set you compute nonconformity scores (e.g. `s = 1 − p(true label)`), take the `⌈(n+1)(1−α)⌉`-th smallest score as threshold `q̂`, and at test time emit the set `{y : p(y) ≥ 1 − q̂}`. The guarantee is distribution-free and finite-sample: `P(true label ∈ C(X)) ≥ 1 − α`, under only exchangeability of calibration and test points [Angelopoulos & Bates].

**Source (opened):** Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*, arXiv:2107.07511 — abstract states sets "are guaranteed to contain the ground truth with a user-specified probability, such as 90%" with "explicit, non-asymptotic guarantees even without distributional assumptions or model assumptions."  
URL: https://arxiv.org/abs/2107.07511

### Current best practice
- **Use split conformal with the finite-sample correction** (`⌈(n+1)(1−α)⌉`, not a plain empirical quantile). At small `n` the naive quantile silently loses the guarantee; minimum certifiable `α` is `1/(n+1)`.
- **Decide only on singletons.** Non-singleton set = ambiguity → abstain / escalate. Empty set = novelty → abstain. This is the standard selective-classification mapping and is what JEV v3 already implements.
- **Mondrian (class-conditional) conformal** when classes are imbalanced or per-class coverage matters: compute a separate `q̂` per class so `P(Y ∈ C(X) | Y = k) ≥ 1 − α` for *every* class, not just on average. Marginal conformal can hit 90% overall while badly under-covering a rare class.
  - **Source (search result read):** MAPIE Mondrian theory doc — "Mondrian Conformal Prediction (MCP) is a method that builds prediction sets with a group-conditional coverage guarantee: P{Y ∈ Ĉ(X) | G = g} ≥ 1 − α", implemented by stratifying calibration data by group and applying split conformal per group.  
    URL: https://github.com/scikit-learn-contrib/mapie/blob/HEAD/doc/theory/mondrian.md
- **Conformal Risk Control (CRC)** generalises coverage to any bounded monotone loss: choose threshold `λ̂` so `E[L(λ̂)] ≤ α`. Use this when the cost of an error is not uniform (e.g. a wrong "approve" costs more than a wrong "escalate").
  - **Source (opened):** Angelopoulos et al., *Conformal Risk Control*, arXiv:2208.02814 — "We extend conformal prediction to control the expected value of any monotone loss function… tight up to an O(1/n) factor," with worked examples bounding false-negative rate and token-level F1.  
    URL: https://arxiv.org/abs/2208.02814
- **Conformal abstention for LLMs** (self-consistency + conformal threshold on response agreement) reliably bounds hallucination rate on QA datasets while abstaining less than log-prob baselines on long-answer data.
  - **Source (opened):** Abbasi Yadkori et al., *Mitigating LLM Hallucinations via Conformal Abstention*, arXiv:2405.01563 (NeurIPS 2024) — "conformal abstention method reliably bounds the hallucination rate on various closed-book, open-domain generative question answering datasets, while also maintaining a significantly less conservative abstention rate… compared to baselines using log-probability scores."  
    URL: https://arxiv.org/abs/2405.01563

### Tooling (lightweight, fits this box)
- **MAPIE** (`scikit-learn-contrib/MAPIE`) — scikit-learn-compatible, BSD-3-Clause, `pip install mapie`, Python ≥3.9 / NumPy ≥1.23 / scikit-learn ≥1.4. Implements split/cross conformal for classification (`score`, `cumulated_score`/APS, `top_k`), risk control, and (per its 2026 notes) LLM-as-Judge risk control + exchangeability tests. For JEV's scale (hundreds of calibration rows, numpy arrays of probabilities) MAPIE is optional — the split-conformal quantile is ~10 lines of numpy — but it is the reference implementation to cross-check against, and its Mondrian support saves hand-rolling per-class thresholds.
  - **Source (opened):** https://github.com/scikit-learn-contrib/MAPIE — "Compute prediction intervals or prediction sets for regression, classification, and time series… Control risks… providing probabilistic guarantees on metrics like recall and precision… implements peer-reviewed algorithms that are model and use case agnostic and possesses theoretical guarantees under minimal assumptions."

### Measured effect (what to expect)
Conformal gating does **not** raise raw accuracy. It converts unquantified error into a **bounded error rate on answered cases + a known abstention rate**. JEV v3's own held-out numbers are the local proof: 91.0% choice coverage at α=0.10, 8/278 certified decisions (6 correct) under the extra ≥0.60 floor — versus v1 policy simulated on the same test at 79/278 decided with 45/79 selective accuracy. The guarantee improved; the models didn't. That is the expected signature of this method family.

### Pitfalls
- Exchangeability breaks under drift (new question types, reworded forms, model swap). Refit `q̂` whenever inputs or backends change; monitor live coverage vs target.
- Marginal coverage can hide per-slice failure (JEV already saw this: aggregate score accuracy masked Laya counting at 0/58 — hence the blind-spot reliability floor). Prefer Mondrian/per-subtype checks where `n` per slice ≥ ~25.
- Small calibration sets give coarse, conservative thresholds (`α ≥ 1/(n+1)` floor). JEV v3 choice `n=362` is adequate for α=0.10; per-subtype Mondrian at `n<50` will be very conservative — pool or abstain by default there.

**Verdict for JEV:** Already the backbone. Highest-value upgrades: (a) Mondrian thresholds per question subtype where calibration `n` suffices, (b) CRC-style asymmetric loss if "approve"-type errors cost more, (c) periodic live-coverage drift check. No new dependencies required.

---

## 2. Self-consistency and permutation / ensemble aggregation

### Measured gains (primary sources)
- **Self-consistency (sample multiple reasoning paths, marginalise to the modal answer):** Wang et al. report GSM8K **+17.9%**, SVAMP **+11.0%**, AQuA **+12.2%**, StrategyQA **+6.4%**, ARC-challenge **+3.9%** over greedy chain-of-thought.
  - **Source (opened):** Wang et al., *Self-Consistency Improves Chain of Thought Reasoning in Language Models*, arXiv:2203.11171.  
    URL: https://arxiv.org/abs/2203.11171
- **Permutation self-consistency (shuffle list order, aggregate rankings to marginalise positional bias):** Tang et al. report improvements "up to **7–18% for GPT-3.5** and **8–16% for LLaMA v2 (70B)**" on five list-ranking datasets, surpassing prior SOTA in passage reranking.
  - **Source (opened):** Tang et al., *Found in the Middle: Permutation Self-Consistency Improves Listwise Ranking*, arXiv:2310.07712.  
    URL: https://arxiv.org/abs/2310.07712

### What this means for JEV (encoder judges, not generators)
JEV's analogue is **permutation-averaged probabilities over option relabelling** — already implemented in v2/v3. Its local measured effect was modest and mixed (v2 perm experiment, n=40: Verdict accuracy 0.375 → 0.40 permutation-averaged; Laya 0.525 → 0.45), and position bias is severe locally: argmax flipped under relabelling for Verdict 40% and Laya 55% of items. That matches the literature's premise (positional bias is real and large) but warns that averaging removes *order* noise, not *knowledge* gaps.

### Known failure mode: correlated errors
Ensembling helps only to the extent that members err **differently**. Two ModernBERT-family encoders (Verdict and Laya share architecture lineage) are *not* proven independent, so their agreement is weaker evidence than independent-model agreement — the v1 "independent agreement boost" was correctly removed in v2/v3 in favour of learned stacking weights (choice: Verdict 0.85 / Laya 0.15). Self-consistency over samples from a *single* model has the same limit: if the model systematically believes a falsehood, all samples agree on the wrong answer. Semantic-entropy authors make the same point explicitly (see §4): the method catches *confabulation* (seed-sensitive, arbitrary errors), not systematic confident mistakes.

**Practical rule:** Treat permutation-averaging as a **bias-reduction + instability detector** (disagreement across permutations → abstain signal), not as an accuracy engine. Keep stacking weights learned on calibration data; never hand-boost for "agreement."

### Cost note for this box
Each extra permutation is a full encoder forward pass on 2 CPU cores. JEV benchmarks (2026-10-04) showed batched multi-question requests help Verdict (0.40s single → 0.72s for ×3) but barely help Laya on long inputs (1.35s → 3.99s for ×3). A fast-lane design (round-1 canonical question; escalate to permutations only when not already certified) is the right cost shape — full permutation averaging on every query is not affordable as the default path.

**Verdict for JEV:** Keep permutation-averaging on the escalated path only. Expected gain: small accuracy lift + a strong abstention signal (permutation disagreement). Do not expect self-consistency alone to fix the ~0.42 raw choice accuracy — that is a capability limit of the backends, not a decoding limit.

---

## 3. Verifier / critic approaches

### Process vs outcome verification (strongest result in this family)
- Lightman et al. (OpenAI), *Let's Verify Step by Step*, trained reward models on PRM800K (800,000 step-level human labels) and found **process supervision significantly outperforms outcome supervision** on MATH: best process-supervised model solves **78%** of a representative MATH test subset (best-of-N selection with the process reward model); active learning improved process-supervision data efficiency **2.6×**.
  - **Source (opened):** Lightman et al., arXiv:2305.20050 — abstract: "process supervision significantly outperforms outcome supervision… Our process-supervised model solves 78% of problems from a representative subset of the MATH test set."  
    URL: https://arxiv.org/abs/2305.20050
  - **Secondary summary with the comparison table (search result read):** majority voting 69.6%, outcome reward model 72.4%, process reward model **78.2%** on MATH.  
    URL: https://github.com/patrickwiloak/genai-research-papers-summarized/blob/HEAD/papers/techniques/51-process-reward-models/summary.md

**Transfer caveat:** PRM800K-scale step labelling is not feasible on this box and not needed for JEV's classification-style decisions. The transferable lesson is narrower: **verify intermediate, checkable steps rather than only final answers** — for JEV that means deterministic checkers for arithmetic/slab/manday sub-steps (see §4), not a trained process reward model.

### LLM-as-judge: how accurate are judges, really?
- **Ceiling (frontier judge, favourable setting):** Zheng et al. (MT-Bench) — GPT-4 as judge achieves **over 80% agreement** with human preferences, "the same level of agreement between humans." The same paper documents position, verbosity, and self-enhancement biases.
  - **Source (opened):** Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*, arXiv:2306.05685.  
    URL: https://arxiv.org/abs/2306.05685
- **Fine print:** Raw % agreement overstates reliability; chance-corrected κ is the honest statistic and is rarely reported in judge papers. Treat "~80% agreement" as a ceiling under good conditions, not a reliability certificate.
- **Small local judges are far weaker — measured:** An independent reliability lab running local Ollama judges on 200 MT-Bench pairs with real human votes found:
  - qwen2.5:3b judge: position-bias flip rate **0.675**, agreement κ = **0.243**; after swap-and-average selective filtering, **κ = 0.624 at 32.5% coverage** (81.5% accuracy on covered cases), validated against random-subset control (κ 0.242, p95 0.379 → lift +0.381).
  - qwen2.5:1.5b judge: flip rate **0.845**, κ ≈ **−0.004** (coin-flip; unusable as a judge even after mitigation).
  - Interpretation recorded by the authors: mitigation "doesn't make the judge smarter; it tells you which verdicts to trust… auto-judge the ~32% it commits to and send the other 68% to a human."
  - **Source (opened):** https://github.com/vbvansh/llm-as-a-judge — headline: "filtering to the verdicts a judge doesn't contradict itself on raised agreement with human votes from κ = 0.243 to κ = 0.624 — but only covers 32.5% of cases."
- **Self-consistency ≠ human agreement:** Tiwari (2026) evaluated local LLaMA-3-8B / Qwen2.5-7B judges against 9 human annotators on 300 responses: Pearson r with humans only **0.275 / 0.340** despite exact self-consistency of **97.3% / 92.3%** — "high self-consistency does not necessarily indicate high agreement with human judgments."
  - **Source (search result read):** arXiv:2609.13824.  
    URL: https://arxiv.org/abs/2609.13824
- **Production blind spots:** A 2026 study of a deployed multi-turn transaction agent found its LLM judge surfaced **well under a quarter** of human-confirmed systematic problems (2 of 9 patterns, 22%; operational gate flagged 0 of 100 rounds in a batch with 23 confirmed defects) — failures were structured (cross-turn state) not random, and routed to the wrong rubric category (113 of 114 relevant rounds scored as "brand voice").
  - **Source (search result read):** Zhang et al., *Catching One in Five: LLM-as-Judge Blind Spots in Production Multi-Turn Transaction Agents*, arXiv:2606.10315.  
    URL: https://arxiv.org/html/2606.10315

### Implication for JEV
Verdict/Laya *are* small local judges. The evidence says: (1) never trust a small judge's raw verdict without a consistency/calibration wrapper — JEV's permutation + conformal gate is exactly the wrapper the literature prescribes; (2) a second small judge from the same family adds limited independent signal (stacking weight 0.15 for Laya reflects this); (3) judge-based verification is a **screening** layer with measured κ, not a certifier. Any future "critic" added to JEV must itself be calibration-measured and conformal-gated, or it just moves the hallucination one layer up.

**Verdict for JEV:** Do not add an LLM-judge layer expecting certification. Do exploit the cheap, proven trick from the reliability lab: **swap-and-average self-consistency as a coverage/κ tradeoff** — it is a special case of the permutation gate already present. Process-verification transfers only as deterministic step-checkers (§4).

---

## 4. Grounding: retrieval, citation verification, deterministic / tool-checked facts

### RAG reduces hallucination — and does not eliminate it (best measured caution)
- Magesh et al. (Stanford RegLab), preregistered evaluation of commercial legal RAG tools marketed as "hallucination-free": Lexis+ AI and Westlaw AI-Assisted Research / Ask Practical Law AI **hallucinated between 17% and 33% of the time**, reduced relative to GPT-4 alone but far from zero.
  - **Source (opened):** Magesh et al., *Hallucination-Free? Assessing the Reliability of Leading AI Legal Research Tools*, arXiv:2405.20362 (J. Empirical Legal Studies 2025).  
    URL: https://arxiv.org/abs/2405.20362
- **Marketing-claim flag:** Vendor phrases "eliminating hallucinations" / "hallucination-free legal citations" are directly contradicted by the measured 17–33% rates above. **Unverified → false as stated.**

### Where grounding *does* deliver large measured gains
The pattern across sources: gains are large when verification is **mechanical** (exact-match, execution, database lookup) and modest when verification is another model's opinion.
- **Deterministic computation:** For arithmetic/slab/manday/count subtypes — precisely where JEV's encoders are weakest (Verdict ranking 3/37, Laya count 0/58 on v3 test) — the correct fix is to *not ask the encoder at all*: parse the numbers and compute in code. A calculator/code path is exact by construction; the residual risk moves to parsing, which is checkable. Tool-use studies report final-answer accuracy gains up to **+19.3 percentage points** from code-interpreter use, while warning of "Tool-Induced Myopia" (models substituting computation for reasoning; reasoning quality degrades, errors shift from arithmetic to logic/assumption) — so tools must assist a checked reasoning path, not replace it.
  - **Source (search result read):** *From Proof to Program: Characterizing Tool-Induced Reasoning Hallucinations in LLMs*, arXiv:2511.10899 — "TaLMs achieve up to a 19.3 percentage point gain in final-answer accuracy" but "TIM present in ~55% of high-risk cases."  
    URL: https://arxiv.org/abs/2511.10899v1
- **Citation / quote grounding:** Requiring verbatim, resolvable citations turns an unverifiable claim into a checkable one. Project-scale measured results (small golden sets — treat as directional, not benchmarks): spec-grounded RAG with citation-enforced retrieval + confidence gating reported hallucination rate **33.3% → 0.0%** on its golden set at the cost of declining 15.4% of answerable questions; a network-config RAG with mandatory citation refinement + 3-tier validation reported hallucination rate **25.7% → 2.9%** (N=35 intents).
  - **Sources (search results read; small-N project reports, flagged as such):**  
    https://github.com/reethj-07/spec-grounded-rag  
    https://github.com/dotdev262/rag-nettwin
- **Semantic entropy (uncertainty over meanings, not tokens):** Farquhar et al., *Nature* 2024 — sample multiple answers, cluster by bidirectional entailment, entropy over meaning-clusters detects *confabulations* at **AUROC 0.790** averaged across 30 model×dataset combinations vs 0.691 (naive entropy), 0.698 (P(True)), 0.687 (embedding regression); stable 0.78–0.81 across scales. Explicit limitation (author-quoted): "If an LLM makes consistent mistakes, this new method won't catch that."
  - **Sources (search results read):** Nature 630, 625–630 (2024), DOI 10.1038/s41586-024-07421-0, via https://github.com/kasmya/ai-auditor/blob/HEAD/lr.md and https://techxplore.com/news/2024-06-hallucinating-generative-advances-reliability-artificial.html

### Implication for JEV
JEV's decisions are classification over short prompts, not long-form generation, so classic RAG/citation machinery mostly does not apply. What *does* apply, in priority order:
1. **Deterministic sub-solvers** for computable subtypes (arithmetic, slab, manday, counting, ranking by a stated key). This is the single largest expected error reduction available, because it removes entire subtype blind spots (0/58, 3/37) rather than shrinking them. Auditable, zero model cost, runs instantly on 2 cores.
2. **Source-bound facts:** where a decision depends on a business fact (target, slab table, roster), look it up from the authoritative file/DB and pass the *value + provenance* into the decision record; never let the encoder recall it from weights.
3. **Abstain-on-missing-evidence:** if retrieval/lookup returns nothing, the conformal gate should see "no evidence" as maximal uncertainty → abstain. (Conformal abstention §1 + Kalai et al. §6 both point this way.)

**Verdict for JEV:** Highest measured error-reduction × feasibility of any family here, via deterministic solvers + authoritative lookups. RAG-for-text-generation is low priority for a classifier system.

---

## 5. Calibration: temperature scaling and beyond

### Foundational result
- Guo et al., *On Calibration of Modern Neural Networks* (ICML 2017): modern deep networks are systematically **overconfident**; **temperature scaling** — a single-parameter variant of Platt scaling, `softmax(z/T)` with `T` fit on held-out data — is "surprisingly effective" and beats more general vector/matrix scaling on most datasets, because "network miscalibration is intrinsically low dimensional." Temperature scaling does **not** change accuracy (argmax preserved); it fixes probability *values* so thresholds mean what they claim.
  - **Source (opened):** Guo et al., arXiv:1706.04599.  
    URL: https://arxiv.org/abs/1706.04599
  - **Independent audit (search result read):** 30 repeated splits — ECE 7.21% → **2.51%**, NLL 0.190 → 0.146, accuracy unchanged 95.70%; but reusing a clean-data temperature after input corruption *worsened* NLL by 8.6% (calibration is regime-specific; refit on drift).  
    URL: https://github.com/aparajeets/pea-004-temperature-scaling

### Method selection by sample size (use this table)
- **Source (opened):** scikit-learn 1.7, *Probability calibration* — https://scikit-learn.org/1.7/modules/calibration.html
  - Sigmoid (Platt): "most effective for small sample sizes"; assumes sigmoid-shaped distortion; fit calibrator on data **independent** of classifier training data or it learns overconfident probabilities.
  - Isotonic (non-parametric, any monotone distortion): "more prone to overfitting, especially on small datasets… will perform as well as or better than sigmoid when there is enough data (**greater than ~1000 samples**) to avoid overfitting." Isotonic introduces ties (can affect AUC); sigmoid is strictly monotonic and preserves ranking.
  
  Practical synthesis used across sources: **< ~1,000 calibration rows → Platt / temperature (1–2 params); ≥ ~1,000 → isotonic becomes viable; neural nets → start with temperature.** JEV v3 calibration sizes (choice n=376, score n=200 per split; 1,000-item total set) sit squarely in temperature/Platt territory — current choice is correct. Isotonic per-subtype would overfit.

### JEV v3 local calibration evidence (from system records, not literature)
- Temperatures fitted: Verdict/choice T=0.934, Verdict/score T=0.400, Laya/choice T=1.344, Laya/score T=1.323.
- Held-out ECE: Verdict/choice 0.0916 → 0.0743 (improved), Laya/choice 0.1644 → 0.1194 (improved), Laya/score 0.2229 → 0.1823 (improved), **Verdict/score 0.0848 → 0.2008 (temperature hurt)** — a clean local example that calibration must be validated per (backend × qtype) on held-out data and dropped where it degrades ECE, exactly as the sklearn guidance prescribes.
- **Conformal calibration ≠ probability calibration:** temperature makes probabilities honest; conformal turns honest probabilities into sets with coverage guarantees. They compose (calibrate → conformalise) and JEV already does both. Do not substitute one for the other.

### Pitfalls
- Fitting the calibrator on training data (or on the reported test split) → optimistic, near-0/1 probabilities. Always a disjoint calibration split (JEV does this).
- Per-class/per-subtype miscalibration can cancel in the global curve (subgroup fairness risk). Check reliability diagrams per subtype where decisions matter.
- Calibration does not survive distribution shift (audit caveat above). Refit on any prompt-form, segment, or model change.

**Verdict for JEV:** Keep temperature scaling, per (backend × qtype), held-out-validated, drop-where-harmful. No change needed except continuing the per-slice ECE checks already in `analyze3.py`. Feasibility: trivial (already implemented).

---

## 6. 2025–2026 developments: driving certified error toward zero in narrow domains

### The incentive diagnosis (2025)
- Kalai, Nachum, Vempala & Zhang (OpenAI / Georgia Tech), *Why Language Models Hallucinate* (4 Sep 2025): hallucinations persist because "training and evaluation procedures reward guessing over acknowledging uncertainty"; under binary grading an "I don't know" is maximally penalised while a confident guess is optimal. Surveyed benchmarks overwhelmingly use binary scoring with no credit for abstention. Proposed fix is socio-technical: change dominant benchmark scoring to reward calibrated abstention.
  - **Source (opened):** arXiv:2509.04664.  
    URL: https://arxiv.org/abs/2509.04664
- **Relevance:** JEV's design (abstention is a first-class, non-penalised outcome; conformal gate decides when *not* to decide) is precisely the posture this paper argues the field should adopt. It also implies a local rule: **never create an internal metric that punishes abstention**, or the system will drift back toward confident guessing.

### What "certified toward zero" honestly looks like in 2025–26 practice
Across the sources above, the only routes with measured, bounded error are combinations of:
1. **Narrow the domain** until sub-problems are mechanically checkable (deterministic solvers, DB lookups, exact-match citations).
2. **Conformal / risk-control gating** so the residual model-decided cases carry a finite-sample error bound at a chosen α, with abstention absorbing the rest.
3. **Human escalation on the abstained tail** — the judge-reliability lab's operating point (auto-decide 32.5% at κ=0.624, route 68% to humans) is the honest template: certified automation on a *subset*, human judgement on the remainder. A "20–30% human validation" sampling/escalation design fits this template, but its exact operating point (which cases, what sampling rate, what overturn authority) is a policy choice that must be set explicitly and then measured — it cannot be derived from the literature, and no source supports a universal percentage.
4. **Continuous coverage monitoring** (live coverage vs nominal 1−α, per-slice) as the drift alarm; MAPIE's 2026 additions (exchangeability tests, adaptive conformal) point the same way.
   - Source: https://github.com/scikit-learn-contrib/MAPIE (2026 notes: "exchangeability tests have been introduced to help users verify when MAPIE can be legitimately applied… new adaptive conformal prediction methods").

### Claims flagged as unverified / marketing
- "Hallucination-free" legal RAG — **refuted** by measured 17–33% (Magesh et al., above).
- "120%+ human-level coding" (or any >100% human claim) — **no source found** defines the denominator, benchmark, or human baseline. Coding capability is also a *different* capability from JEV's encoder classification: Verdict/Laya do not generate code. Any coding claim would require a code-generating model + executable test verification + a named benchmark (e.g. SWE-bench-style pass rates) with human comparison measured identically. Until then: **aspiration, not a result.**
- Small-project "0.0% hallucination" headlines (e.g. spec-grounded RAG 33.3%→0.0%) — real on their golden sets but small-N and domain-specific; **directional only**, not transferable guarantees.

---

## Ranked recommendations for JEV (measured error reduction × feasibility on this box)

Scoring: error reduction judged from measured numbers above + JEV's own v3 subtype data; feasibility judged for 2-core CPU, no heavy downloads, auditable-code preference.

| Rank | Technique | Expected gain (evidence) | Feasibility here | Action |
|---|---|---|---|---|
| 1 | **Deterministic sub-solvers + authoritative lookups** for arithmetic / slab / manday / count / ranking subtypes; encoder never computes | Removes whole blind spots (Laya count 0/58, Verdict ranking 3/37 → exact by construction); tool-use literature +19.3pp final-answer accuracy | **High** — pure Python, instant, fully auditable | Build parsers/computers per subtype; route computable items away from encoders; log inputs→computed result as provenance |
| 2 | **Conformal gating (already live) + Mondrian per-subtype thresholds + CRC asymmetric loss** | Bounded error at chosen α on answered cases; v3 already 91.0% coverage @ α=0.10; Mondrian fixes per-class under-coverage | **High** — extends existing `consensus.py`; optional MAPIE cross-check | Add Mondrian where per-subtype calib n ≥ ~50–100; consider CRC if error costs are asymmetric; keep singleton + ≥0.60 certified floor |
| 3 | **Fast-lane + escalated permutation-averaging** (round-1 certified → decide; else permute) | Permutation SC literature +7–18% (ranking); locally removes order-bias flips (40–55%) and yields disagreement→abstain signal; small raw-accuracy lift expected | **High** — batched requests measured (Verdict ×3 in 0.72s); keeps CPU cost bounded | Implement as designed: `fast_lane` flag in audit; score path stays single-round |
| 4 | **Temperature calibration, per (backend × qtype), held-out-validated** (already live) | ECE roughly halved in audit (7.21%→2.51%); JEV v3 ECE improved in 3 of 4 cells | **High** — already implemented | Keep; retain drop-where-harmful rule (Verdict/score case); refit on any drift |
| 5 | **Swap-and-average judge self-consistency as selective filter** | Local-judge κ 0.243 → 0.624 at 32.5% coverage (measured, small judges) | **Medium-High** — subset of #3; no new model | Fold into #3's escalation logic; report coverage + selective accuracy separately, never a single blended number |
| 6 | **Human escalation on abstained tail (+ sampled validation of certified decisions)** | Converts residual risk into human-reviewed cases; the only route the evidence supports for near-zero *delivered* error | **Medium** — needs an explicit policy (which cases, sampling rate, overturn rule) set by the operator; literature gives no universal % | Propose operating point, measure overturn rate, tune; never present sampling % as literature-derived |
| 7 | **Semantic-entropy / confabulation detection** | AUROC 0.790 detection (generative QA) | **Low for JEV** — needs sampled generations + entailment clustering; JEV is encoder classification. Permutation disagreement (#3) is the local analogue | Skip; use permutation disagreement instead |
| 8 | **LLM-as-judge / trained PRM as certifier** | Frontier judge ~80% agreement (ceiling); small judges κ≈0.24–0.62 only with selective filtering; PRM 78% needs 800k step labels | **Low** — no suitable local judge; PRM training infeasible here; judge would itself need gating | Do not adopt as certifier. Revisit only with a measured, conformal-gated critic |

### What *not* to do
- Do not chase raw accuracy by lowering the certified floor or punishing abstention (Kalai et al.: that incentive is the root cause of confident hallucination).
- Do not treat Verdict+Laya agreement as independent confirmation (shared ModernBERT lineage; stacking weights already reflect this).
- Do not adopt isotonic calibration at current calibration sizes (< ~1,000/slice) — overfits (sklearn guidance).
- Do not add heavy frameworks/models for marginal gains; every adopted item above runs in the existing Python/numpy stack.

---

## Source index (all opened/read 2026-10-04)

**Opened (browser.open):**
1. Angelopoulos & Bates, conformal gentle introduction — https://arxiv.org/abs/2107.07511
2. Angelopoulos et al., Conformal Risk Control — https://arxiv.org/abs/2208.02814
3. Abbasi Yadkori et al., Conformal Abstention — https://arxiv.org/abs/2405.01563
4. Wang et al., Self-Consistency — https://arxiv.org/abs/2203.11171
5. Tang et al., Permutation Self-Consistency — https://arxiv.org/abs/2310.07712
6. Lightman et al., Let's Verify Step by Step — https://arxiv.org/abs/2305.20050
7. Zheng et al., MT-Bench / LLM-as-a-Judge — https://arxiv.org/abs/2306.05685
8. Magesh et al., Legal RAG hallucination — https://arxiv.org/abs/2405.20362
9. Guo et al., Calibration of Modern Neural Networks — https://arxiv.org/abs/1706.04599
10. Kalai et al., Why Language Models Hallucinate — https://arxiv.org/abs/2509.04664
11. scikit-learn Probability Calibration — https://scikit-learn.org/1.7/modules/calibration.html
12. MAPIE repository — https://github.com/scikit-learn-contrib/MAPIE
13. LLM-as-a-Judge reliability lab (local judges) — https://github.com/vbvansh/llm-as-a-judge

**Read via search results (primary/paper-level where noted):**
14. MAPIE Mondrian theory — https://github.com/scikit-learn-contrib/mapie/blob/HEAD/doc/theory/mondrian.md
15. Farquhar et al., Semantic Entropy, Nature 2024 (DOI 10.1038/s41586-024-07421-0) — via https://github.com/kasmya/ai-auditor/blob/HEAD/lr.md
16. Tool-Induced Myopia / tool-use gains — https://arxiv.org/abs/2511.10899v1
17. Tiwari, local LLM judges vs humans — https://arxiv.org/abs/2609.13824
18. Zhang et al., LLM-judge production blind spots — https://arxiv.org/html/2606.10315
19. Temperature-scaling independent audit — https://github.com/aparajeets/pea-004-temperature-scaling
20. PRM summary table (majority 69.6 / ORM 72.4 / PRM 78.2) — https://github.com/patrickwiloak/genai-research-papers-summarized/blob/HEAD/papers/techniques/51-process-reward-models/summary.md
21. Small-N grounding projects (flagged directional) — https://github.com/reethj-07/spec-grounded-rag ; https://github.com/dotdev262/rag-nettwin

*End of report.*
