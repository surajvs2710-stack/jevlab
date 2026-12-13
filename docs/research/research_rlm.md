# Recursive Language Models (RLM) — Deep Research Report
**Date:** 2026-10-04 (IST) · **Scope:** Original MIT work + implementations + related inference-time methods + applicability to local JEV (Verdict 151M / Laya 421M, 2-core VM)

> Honesty line: RLM does **not** "fully remove hallucination." No inference method does. What the evidence supports is *measured reduction* via decomposition + programmatic verification + conformal abstention — which is exactly the direction your JEV v3 already took. Numbers below are copied from sources I opened; where evidence is thin, it says so.

---

## 1. The original RLM work — verified

**Paper:** "Recursive Language Models", Alex L. Zhang, Tim Kraska, Omar Khattab (MIT CSAIL)
- arXiv:2512.24601 — v1 submitted 31 Dec 2025, v3 revised 11 May 2026. [Source: https://arxiv.org/abs/2512.24601v3 — opened]
- Blog (Oct 2025, earlier results): https://alexzhang13.github.io/blog/2025/rlm/ — opened
- Code: https://github.com/alexzhang13/rlm — opened (see §2)

**Status caveat:** arXiv preprint, not yet peer-reviewed in a published venue as of v3 (the author's blog now claims "accepted to NeurIPS 2026"; treat as author-claimed, not independently verified here). Independent reproduction exists (see §1.4) and partially contradicts the "deeper is better" intuition.

### 1.1 What the method is

Standard LM call: `M(query, context) → answer`, with the whole context stuffed into the window. Problems: (a) hard window limit, (b) **context rot** — quality degrades as input grows even inside the window.

RLM replaces the call with `RLM_M(query, context)` — same text→text interface, different internals [blog, opened]:

1. The long context `C` is loaded as a **variable in a Python REPL** (external environment), *not* pasted into the root LM's prompt. The root LM (depth 0) sees only the query + metadata (e.g. context length).
2. The root LM **writes code** to interact with `C`: peek at slices, `grep`/regex-filter, partition into chunks, transform.
3. Inside the REPL it can call `llm_query(...)` (sub-LM call, typically a cheaper model) or recursively `rlm_query(...)` over a chunk. Sub-results return as **variables**, not as text dumped into the parent's context.
4. It iterates (code → truncated stdout observation → more code) and terminates with `FINAL(answer)` or `FINAL_VAR(varname)`.

Key properties claimed by the authors:
- No summarization/compaction step (no forced information loss), no pre-built index (unlike RAG) — the model decides adaptively what to read [blog].
- Emergent strategies observed without training: regex filtering, chunk+map with sub-calls, answer verification via a fresh sub-LM, and building long outputs programmatically in variables [blog §"What is the RLM doing?"].
- Depth semantics: depth=0 = REPL only, no sub-calls; depth=1 = root calls plain LMs; depth≥2 = sub-calls are themselves RLMs. The paper's main GPT-5 results use depth 1–3; the original blog experiments used depth=1 only.

### 1.2 Measured results (v3, Table 1 — as reported in the paper; via opened secondary transcriptions of Table 1, cross-checked against the arXiv abstract)

Benchmarks: CodeQA (23K–4.2M tokens), BrowseComp+ 1K docs (6M–11M tokens), OOLONG (131K tokens), OOLONG-Pairs (32K tokens, quadratic-complexity pairing task).

**GPT-5 as root, GPT-5-mini sub-calls** [paper Table 1, transcribed at https://github.com/zeuikli/cc-workspace-docs/blob/HEAD/docs/research/papers/2025-12-31-recursive-language-models-2512-24601.md and https://github.com/kzinmr/ai-topics/blob/HEAD/wiki/concepts/rlm-recursive-language-models.md — both opened via search results]:

| Method | CodeQA | BrowseComp+ | OOLONG | OOLONG-Pairs |
|---|---|---|---|---|
| Base GPT-5 | 24.0* | 0.0* | 44.0 | 0.1 |
| CodeAct + BM25 | 22.0* | 51.0 | 38.0 | 24.7 |
| CodeAct + sub-calls | 24.0* | 0.0* | 40.0 | 28.4 |
| Compaction agent | 58.0 | 70.5 | 46.0 | 0.1 |
| OpenCode (+ context offloading) | 64.0 | 94.0 | 52.0 | 4.8 |
| Claude Code (Opus 4.1) | 12.0* | 0.0* | 40.2 | 0.1 |
| RLM depth=0 | 58.0 | 88.0 | 36.0 | 43.9 |
| RLM depth=1 | 62.0 | 91.3 | 56.0 | 58.0 |
| RLM depth=2 | **66.0** | **92.0** | 56.5 | 65.5 |
| RLM depth=3 | 58.0 | 92.0 | 58.0 | **76.0** |

(* = method sometimes hit context limits.) Abstract headline (v3): median improvement vs baselines across benchmarks — **+26% vs compaction, +130% vs CodeAct-with-sub-calls, +13% vs Claude Code**, at comparable cost [https://arxiv.org/abs/2512.24601v3 — opened].

**Blog-era result (Oct 2025, depth=1, OOLONG trec_coarse):** RLM(GPT-5-mini) beat GPT-5 by >34 points (~114% relative) at 132K tokens, and by ~15 points (~49%) at 263K tokens, at roughly equal/cheaper median cost; ablating recursion (REPL only) cost ~10% [https://alexzhang13.github.io/blog/2025/rlm/ — opened].

**Trained small model:** RLM-Qwen3-8B (post-trained around the scaffold) beats base Qwen3-8B by **28.3% on average** (abstract v3; earlier text said median 28%) and approaches vanilla GPT-5 on three long-context tasks [arXiv abstract — opened].

**Cost:** authors report comparable or cheaper per query than baselines because the model selectively views chunks instead of processing the full input per token; but variance is high — 95th-percentile trajectories can be 3–5× more expensive when many recursive calls fire [blog; secondary summary at https://medium.com/@ahmealy/recursive-language-models-how-mit-researchers-cracked-the-context-window-problem-2936d7ea0b88 via search]. Do not quote "cheaper" without the variance caveat.

### 1.3 What RLM is *not*

- Not a new model architecture and (for the GPT-5 results) not fine-tuning — it's an inference scaffold around an existing LM.
- The benchmarks are long-context retrieval/aggregation tasks. The paper does **not** claim gains on short prompts, and a reproduction (below) shows RLM can *hurt* on simple tasks.
- "Handles 10M+ tokens" means: the REPL holds the tokens as data; no single LM call sees more than a chunk. Effective, but it is an engineering property of the harness, not the model "understanding 10M tokens" in one pass.

### 1.4 Independent reproduction — the cautionary result

Daren Wang, "Think, But Don't Overthink: Reproducing Recursive Language Models", arXiv:2603.02615v1, submitted 3 Mar 2026 [https://arxiv.org/abs/2603.02615v1 — opened]:

- Depth=1 RLM boosted DeepSeek v3.2 from **0.0% → 42.1% on OOLONG** (complex task) — confirms the core effect.
- **Depth=2 broke down**: models "overthink", spawn endless sub-calls, format collapse, parametric hallucinations; latency exploded e.g. **3.6s → 344.5s** on S-NIAH for DeepSeek v3.2.
- RLM on *simple* tasks or on models with already-strong context handling (Kimi K2) **reduced** accuracy.
- Caveat from the reproduction itself: single run, 20 samples/condition (cost constraints) — directional, not statistically tight. Still, it is the only independent check found, and it directly supports hard sub-call budgets and depth=1 default.

---

## 2. Public implementations / repos (all opened unless noted)

| Repo | What | Activity / license (as displayed on GitHub when opened) |
|---|---|---|
| https://github.com/alexzhang13/rlm | Official MIT OASYS inference library (`pip install rlms`, Python ≥3.11). REPL envs: local (host `exec`), IPython, Docker, Modal, Prime, Daytona, E2B. Providers: OpenAI, Anthropic, OpenRouter, Portkey, local via vLLM. Includes RL training harness (`training/` via Prime `verifiers`/`prime-rl`) and a trajectory visualizer. | 5,657 stars, 909 forks, 143 commits, 6 releases, created 2025-12-20. **MIT.** Actively maintained by paper authors. [opened] |
| https://github.com/alexzhang13/rlm-minimal | Author's gist-like minimal version: `rlm_repl.py` + `exec`-based `repl.py`, depth=1 sub-calls, OpenAI client. The right thing to *read* (a few hundred lines) if you want the essence without adopting the framework. | 865 stars, 142 forks, 8 commits, created 2025-10-16. **MIT.** [opened] |
| DSPy `dspy.RLM` (Stanford NLP) | RLM as a typed DSPy module: `dspy.RLM("context, query -> answer", max_iters=20, max_llm_calls=50, sub_lm=...)`, sandboxed Python via Deno/Pyodide. This is the "library" route most Python teams would actually adopt; listed in the official repo's "used in the wild". | Docs transcribed at https://github.com/typesafeainate/dspy-typesafeify/blob/HEAD/docs/docs/api/modules/RLM.md and https://github.com/netzkontrast/dspy-agent-skills/blob/HEAD/skills/dspy-rlm-module/SKILL.md [via search]. DSPy itself is a large framework — heavyweight for this VM. |
| https://github.com/Laurian/rlm-langgraph | LangGraph re-implementation: graph loop Initialize → LLM → Execute Code → Sub-LLM → FINAL check, with checkpointing. | 4 stars, 3 commits, created 2026-01-08. License shown as "Other (NOASSERTION)" on the repo page (README says MIT — **inconsistent; verify before any use**). Immature. [opened] |
| https://github.com/alexgromer/rlm | Independent small model-agnostic reference implementation (Algorithm 1 of the paper), provider-swappable incl. local Claude Code CLI. | Found via search; not opened in full — treat activity/license as UNVERIFIED until checked. |
| https://github.com/fullstackwebdev/rlm_repl , https://github.com/ysz/recursive-llm , https://github.com/codecrack3/Recursive-Language-Models-RLM-with-DSpy | Community ports (REPL-based; DSPy-based). Useful as reading material; the DSPy one notes sequential REPL execution and no prefix caching as limitations. | Via search results; licenses/activity UNVERIFIED here. |

Ecosystem note from the official README [opened]: RLMs are already integrated downstream (DSPy.RLM, Prime Intellect agent, Ax, HALO auto-optimization loop, `rlm-cli`). The technique is diffusing as a *pattern*, not just one repo — which matters for §4: you can take the pattern without taking the dependency.

**Security note for `rlms` local mode (from the README itself):** the default `LocalREPL` executes model-written code via `exec` in the host process with the host's dependencies — "generally safe, but should not be used for production settings" [https://github.com/alexzhang13/rlm — opened]. On this VM, that means: if ever adopted, use the Docker/IPython-subprocess env or don't run it at all. For our purposes (§4) we don't need their REPL — Muse already has a code-execution environment (this VM + tools).

---

## 3. Closely related inference-time methods (with measured effects)

These are the load-bearing relatives — each isolates one ingredient of RLM so you can adopt ingredients separately.

### 3.1 CodeAct — executable code as the action space (the REPL half of RLM)
Wang et al., ICML 2024, arXiv:2402.01030 [https://arxiv.org/abs/2402.01030 — opened]. Replace JSON/text tool calls with Python code executed in an interpreter, observations fed back, multi-turn revision. Across 17 LLMs (API-Bank + new benchmark): **up to +20% success rate** vs JSON/text action baselines. RLM = CodeAct-style harness + context-as-variable + recursive sub-calls. The RLM paper's own baseline "CodeAct + sub-calls" underperforms full RLM badly on OOLONG-Pairs (28.4 vs 58.0–76.0), i.e. the gain is not "code actions" alone — it's the *context-as-environment* discipline.

### 3.2 Self-consistency — sample, then vote (the cheapest confusion-reducer)
Wang et al., ICLR 2023, arXiv:2203.11171 [https://arxiv.org/abs/2203.11171 — opened]. Sample diverse CoT paths, majority-vote the final answer. Gains with PaLM 540B: **GSM8K +17.9, SVAMP +11.0, AQuA +12.2, StrategyQA +6.4, ARC +3.9 points**. Cost: N× inference (typically N=5–20 captures most of the gain). This is the direct ancestor of your "ask under 3 permutations and average" — and the literature says you're leaving accuracy on the table by only permuting *option order* rather than sampling diverse *reasoning*, though for encoder classifiers permutation-averaging is the correct analogue (they don't produce reasoning paths).

### 3.3 Least-to-Most — explicit decomposition before solving
Zhou et al., ICLR 2023, arXiv:2205.10625 (results via search transcription of the paper PDF [https://arxiv.org/pdf/2205.10625]). Two-stage: decompose into ordered subproblems, solve sequentially with prior answers in context. GSM8K 60.87 → 62.39 (small), but ≥5-step problems 39.07 → 45.23, DROP football 59.56 → 73.42, and SCAN length-split ~16% (CoT) → ≥99%. Lesson: decomposition pays most exactly where single-pass fails — long, compositional, information-dense tasks. Same shape as RLM's advantage profile.

### 3.4 Conformal abstention — a *guarantee*, not a heuristic (your current JEV gate, in the literature)
Abbasi Yadkori et al. (Google DeepMind), "Mitigating LLM Hallucinations via Conformal Abstention", arXiv:2405.01563, NeurIPS 2024 [https://arxiv.org/abs/2405.01563 — opened]. Sample multiple responses, self-evaluate pairwise similarity, calibrate an abstention threshold with conformal prediction so the hallucination rate among *answered* queries is bounded at a chosen level; less conservative than logprob thresholds on long responses (Temporal Sequences), comparable on TriviaQA. This is the peer-reviewed backing for exactly what your v3 split-conformal gate (α=0.10, 91.0% measured coverage on n=278) does with classifier probabilities instead of sampled generations. Your implementation is methodologically orthodox — keep it, cite this.

### 3.5 Human-in-the-loop gates (the "20–30% human val" ingredient)
No single canonical paper with a "20–30%" figure was found — **anyone quoting an optimal human-review percentage is selling something; the evidence base for a specific percentage is thin.** What exists: LangGraph-style `interrupt()` gates placed immediately before side effects, with checkpointer persistence, gate node side-effect-free, human can edit (not just approve/reject), resume value validated, audit-logged [https://github.com/aammartufail/eleven_ai_agents_for_begineers_to_advance_level_developers/blob/HEAD/course/modules/07_human_in_the_loop.md via search], and workflow-level approval nodes after automated test/review loops in AI-coding harnesses (e.g. Archon: plan → implement loop until tests pass → review → human approve → PR) [https://github.com/tatonka21/archon via search]. The defensible design rule from practice: gate on *irreversible/side-effecting* actions and on *low-confidence* outputs — which lets a conformal threshold decide what fraction reaches the human, instead of fixing 20–30% a priori. In your v3, certified decisions were 8/278 on adversarial validation items but live questions certified at 0.76–0.80 probability; a gate keyed to "not certified → human sees the narrowed set" naturally lands in a minority-review regime without an arbitrary quota.

---

## 4. Applicability verdict for OUR environment

Environment facts (from project context, verified 2026-09-30 → 2026-10-04): 2 CPUs, ~7–8 GB RAM; Verdict (151M ModernBERT+GLiClass, :8080) and Laya (~421M, :8090) are **encoder classifiers**, not generative LMs — they return choice/score probabilities, cannot write code, cannot be "sub-LMs" in the RLM sense, and cannot be weight-trained here (Laya ships inference-only). The reasoner is the frontier LLM (Muse) with a real code-execution environment (this VM). Standing user preference: lightweight/auditable over big frameworks; everything local except explicit opt-in.

### 4a. What transfers to the local JEV decision layer (Verdict/Laya consensus)

RLM proper does **not** transfer: there is no generative model locally to recurse with, and recursion depth ≥2 is contraindicated by the reproduction anyway. What transfers is RLM's *decomposition of the decision itself*, mapped onto classifier calls:

1. **Partition-then-aggregate decisions (REPL "map" without an LLM).** For a multi-part question (e.g. "approve if stock OK AND margin OK AND no open complaint"), don't ask one 3-option question — decompose into atomic sub-questions, ask each under the existing 3 permutations, and combine deterministically in Python. This is Least-to-Most/CodeAct logic with encoders, and it attacks your measured weakness head-on: your per-subtype accuracy is wildly uneven (verdict arithmetic 0.661 vs ranking 0.081), so atomic questions let you route each subtype to the backend that's actually reliable on it (you already have the subtype table to do this). Expected benefit: fewer "confused" composite abstentions; cost: ~2–3× classifier calls per decision, still seconds on CPU. Evidence: §3.3 + your own subtype data.
2. **Keep the conformal gate as the single source of "certified"** — it already implements §3.4. Add the abstention output as a first-class *human-val queue item* (narrowed prediction set + both models' probabilities), which is precisely the "small human validation" mechanism requested, with the fraction emerging from α rather than a fixed 20–30%.
3. **Answer-verification sub-call (RLM's emergent verify pattern), encoder-style:** when the fast lane (§5) certifies, fire one extra *adversarially rephrased* question ("Which option should be REJECTED?") and require consistency. Cheap (one batched call), directly targets the 40–55% option-relabelling flip rate you measured.
4. **Do NOT** try to make Verdict/Laya generate rationales or self-verify in text — they're classifiers; a text rationale from the frontier model *about* their output is narration, not verification. Verification must be numeric (probability + conformal set) or human.

### 4b. What transfers to the agent's own task-execution loop (Muse system level)

This is where RLM genuinely applies, because Muse *is* a frontier LM with a REPL (the VM):

1. **Context-as-environment, not context-as-prompt.** For big inputs (master Excel, LeverEDGE exports, long logs), load data into files/variables and interrogate programmatically (grep, slice, pandas) instead of pasting into the conversation. This is already your ATLAS doctrine ("every number traces to a database row"); RLM is independent confirmation + a name for it. Measured upside in-paper: the difference between 0.1 and 58.0 on OOLONG-Pairs is mostly this discipline.
2. **Depth-1 recursive sub-calls with hard budgets.** Spawn subagents (you already can) for chunk-level semantic work — one level deep, explicit caps (max sub-calls, max iterations, wall-clock), results returned as compact variables/summaries, never raw dumps into the parent context. The reproduction paper is the warning label: depth≥2 and unbounded loops cause overthinking, format collapse and 100× latency [arXiv:2603.02615]. Budget defaults from DSPy.RLM practice: `max_iters≈20, max_llm_calls≈50` as *outer* caps — for this VM/user, tighter (e.g. ≤8 sub-calls/task) is saner.
3. **Programmatic verification before narration (CodeAct + Guardian Protocol).** Compute in code, verify in code (reconciliation to the paisa, citation resolution), let the LLM narrate only validated cells. CodeAct's +20% and RLM's verification pattern both point the same way; your IDENTITY.md Pass-10 AI-guard is already this. Keep it non-negotiable.
4. **The rlm-minimal pattern as a *reading* reference, not a dependency.** ~A few hundred lines, MIT, depth=1, `exec`-REPL: worth studying if you ever build a local "ask a big document" tool driven by the frontier model. Do **not** install `rlms` or DSPy on this 2-core box for production use: sandbox runtimes (Deno/Pyodide, Docker) + framework weight buy nothing here because the frontier model already has native tools, and the local-REPL `exec` mode is flagged unsafe-for-production by its own README.
5. **Human-val gate placement:** immediately before irreversible actions (sending mail, submitting on LeverEDGE, publishing a report) and on any non-certified JEV output — interrupt, show the narrowed option set + evidence, accept edit-not-just-approve, log who/when. This satisfies "20–30% human val" as an *emergent* rate (tune α / the 0.60 floor to land there on live traffic) rather than a quota that would force reviewing easy cases or skipping hard ones. Claim check: "120%+ human-level coding" is not a measurable property any source supports; the honest target is *fewer unreviewed errors reaching side effects*, measured by gate catch-rate — say so to the user.

### 4c. What NOT to do

- Don't run RLM recursion with Verdict/Laya as sub-models (they can't generate; category error).
- Don't import the full `rlms`/DSPy stack locally (weight, sandbox risk, no benefit over native tools).
- Don't add recursion depth beyond 1 anywhere (reproduction evidence).
- Don't chase "zero hallucination" claims from blogs/Medium — the paper itself reports accuracy well below 100% on every benchmark (best cell 94.0 for a *baseline* with offloading; RLM best 92.0). The guarantee you can honestly offer is conformal: *when the system answers, the error rate is bounded; otherwise it abstains and shows its work.*

---

## 5. Connection to the speed work already in flight

Your adaptive fast path (round-1 canonical question → certify if singleton + top ≥0.60 + both models agree; else one batched call with remaining permutations) is, in RLM vocabulary, a **budgeted depth-1 policy with early exit** — the same shape the literature supports (spend compute only when the cheap pass is uncertain; cf. self-consistency gains saturating at small N, and the reproduction's warning against always-on recursion). Recommendation: ship it as designed, and add the §4a.3 adversarial-rephrase check *only* on the escalated path (where doubt already exists), keeping the fast lane at ~1.4s.

---

## Sources actually opened/read (no citation without an open)

1. https://arxiv.org/abs/2512.24601v3 — RLM paper abstract + metadata (v3).
2. https://arxiv.org/abs/2512.24601v1 — v1 abstract (two-orders-of-magnitude claim).
3. https://alexzhang13.github.io/blog/2025/rlm/ — method, OOLONG/BrowseComp+ blog results, emergent strategies, limitations.
4. https://github.com/alexzhang13/rlm — official repo (stars/license/envs/safety note).
5. https://github.com/alexzhang13/rlm-minimal — minimal implementation.
6. https://github.com/Laurian/rlm-langgraph — LangGraph port (license inconsistency flagged).
7. https://arxiv.org/abs/2603.02615v1 — independent reproduction (depth-2 failure, latency explosion).
8. https://arxiv.org/abs/2402.01030 — CodeAct (+20% success).
9. https://arxiv.org/abs/2203.11171 — Self-consistency (+17.9 GSM8K etc.).
10. https://arxiv.org/abs/2405.01563 — Conformal abstention (NeurIPS 2024).
11. Search-result transcriptions of RLM Table 1: https://github.com/zeuikli/cc-workspace-docs/blob/HEAD/docs/research/papers/2025-12-31-recursive-language-models-2512-24601.md ; https://github.com/kzinmr/ai-topics/blob/HEAD/wiki/concepts/rlm-recursive-language-models.md ; Least-to-Most table via https://arxiv.org/pdf/2205.10625 (search transcription). Table numbers should be re-checked against the v3 PDF before any external publication.

*Prepared for the local JEV optimisation task, 2026-10-04. Companion files: `calibration3.json` (live policy), `consensus.py`.*
