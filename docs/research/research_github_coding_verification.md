# Verified / Superhuman-Reliability Coding Workflows — GitHub Research

**Date verified:** 2026-10-04 (all figures below were read off each repo's GitHub page on this date via `browser.open`; where a fact comes from a search-result snippet instead of the repo page, it is explicitly marked **[snippet]** or **[unverified]**).

**Target environment:** 2-CPU / ~7 GB RAM Linux box. In every design below, the box *orchestrates*; LLM inference happens via API (or a small local model), so "fits the box" means the tooling itself is light — test/mutation runs are the CPU cost and must be scoped.

**How to read the correctness claims.** Three honesty tiers are used throughout:
- **Measured** — a benchmark or paper number produced by running tests (e.g. SWE-bench resolve rate). Note: SWE-bench resolve rate = "patch passes the benchmark's FAIL_TO_PASS + PASS_TO_PASS tests"; it is *not* a production-correctness certificate.
- **Benchmark claim** — a number the project itself advertises, tied to a public leaderboard but dependent on model/config.
- **Marketing** — unquantified or vendor-tier claims; treated as non-evidence.

---

## 1. Generation loops & agent harnesses

### 1.1 mini-swe-agent — SWE-agent/mini-swe-agent
- **URL:** https://github.com/SWE-agent/mini-swe-agent
- **Stars:** 8,181 · **License:** MIT · **Created:** 2025-06-28 · **Current commit:** `04d809c` (a third-party research card dates this commit 2026-09-03 **[snippet]**; 65 releases/tags indicate very active maintenance)
- **What it is:** ~100-line bash-only agent. The LLM gets exactly one tool — bash — executed via independent `subprocess.run` calls; the message list *is* the trajectory (fully inspectable/replayable). No tool-calling API required, so it works with any model via LiteLLM/OpenRouter/etc. Environments: local, docker/podman, singularity/apptainer, **bubblewrap**, contree. The SWE-bench harness itself uses mini for inference (`swebench infer … generate predictions with mini-SWE-agent`, seen on the SWE-bench README).
- **Runtime:** Python (≥3.10 per third-party card **[snippet]**); needs bash; sandbox needs Docker or bubblewrap. The box only orchestrates — LLM compute is remote.
- **Fits 2-CPU/7 GB?** **Yes — the best fit of any harness found.** Trivial footprint; run sandboxed with bubblewrap if Docker is heavy.
- **Correctness claim:** ">74% on SWE-bench Verified" — **benchmark claim** (leaderboard-backed, model-dependent; the harness is model-agnostic so the number belongs to the model+scaffold pair, not the scaffold alone).

### 1.2 SWE-agent — SWE-agent/SWE-agent
- **URL:** https://github.com/SWE-agent/SWE-agent
- **Stars:** 20,479 · **License:** MIT · **Created:** 2024-04-02 · **Current commit:** `3ea751c` (third-party card dates it 2026-07-16 **[snippet]**)
- **What it is:** The original config-driven agent: Jinja prompts, shell tool bundles uploaded into a SWE-ReX sandbox, optional retry/review loops that sample several attempts and pick one. **Its own README says development has moved to mini-swe-agent, which "has superseded SWE-agent," and recommends mini going forward.**
- **Runtime:** Python ≥3.11 + SWE-ReX (Docker-based sandboxing) **[partly snippet]**.
- **Fits 2-CPU/7 GB?** Marginal — heavier than mini, Docker sandbox overhead. No advantage over mini for our pipeline.
- **Correctness claim:** "State of the art on SWE-bench among open-source projects" — **marketing** (unquantified on the page). A third-party skill doc cited 43.2% (Claude Sonnet 4.5) **[snippet, unverified]** — not used here.

### 1.3 Agentless — OpenAutoCoder/Agentless
- **URL:** https://github.com/OpenAutoCoder/Agentless
- **Stars:** 2,119 · **License:** MIT · **Created:** 2024-06-30 · **Current commit:** `5ce5888` · only 32 commits; README news ends Dec 2024 → **appears dormant** (inference from page content)
- **What it is:** A deliberately *non-agentic* fixed pipeline (paper: arXiv:2407.01489, Xia et al., UIUC): (1) hierarchical localization file→class/function→edit lines, (2) sample multiple candidate patches, (3) patch validation — run selected regression tests + an LLM-written reproduction test, re-rank, submit one. The LLM never chooses its next action.
- **Runtime:** conda Python 3.11 (README); LLM API key.
- **Fits the box?** The code would run, but it's a dormant research artifact — **adapt the pipeline shape, don't adopt the code.**
- **Correctness claim:** README reports 40.7% SWE-bench Lite / 50.8% Verified with Claude 3.5 Sonnet (Dec 2024), ~$0.34/issue for v1 — **measured** (paper-backed) but for 2024-era models; the durable lesson is architectural: fixed localize→repair→validate beat agent loops per dollar, and most failures were localization failures.

### 1.4 OpenHands — OpenHands/OpenHands
- **URL:** https://github.com/OpenHands/OpenHands
- **Stars:** 89,899 · **License:** MIT · **Created:** 2024-03-13 · **Current commit:** `a6bba78` · 8,382 commits, 143 releases — very active
- **What it is:** Now "Agent Canvas" — a self-hosted control center (React/TS frontend + agent server + automation backend) for running OpenHands/Claude Code/Codex/ACP agents locally, in Docker, or on VMs/cloud, with scheduling/webhook automations.
- **Runtime:** Node.js 24 + `uv`; Docker sandbox recommended. (Interesting hygiene signal: the repo itself ships a `stryker.config.mjs` — mutation testing in production use.)
- **Fits 2-CPU/7 GB?** **No, not as a resident platform** — full stack + per-conversation Docker sandboxes is too much for this box, and it's a control plane, not a verification tool. **Skip the install; borrow its sandbox-isolation pattern.**

---

## 2. Measurement / certification harness

### 2.1 SWE-bench — SWE-bench/SWE-bench
- **URL:** https://github.com/SWE-bench/SWE-bench
- **Stars:** 5,964 · **License:** MIT · **Created:** 2023-10-04 · **Current commit:** `02e7a74` · README news dated Sep 1, 2026 → active
- **What it is:** The standard benchmark + Docker evaluation harness: given repo+issue, a patch is graded by **FAIL_TO_PASS** (tests that must flip to passing) and **PASS_TO_PASS** (tests that must not regress). Datasets: full (2,294 issues, 12 Python repos), Verified (500, human-confirmed solvable), Lite, Multimodal, Multilingual.
- **Runtime:** Docker; **the README itself recommends ≥120 GB free storage, 16 GB RAM, 8 CPU cores** — the full harness **does not fit this box**. Cloud paths exist (sb-cli/AWS, Modal).
- **Fits the box?** **Adopt the pattern, not the full harness.** Build a *local regression pack*: every real bug the pipeline fixes becomes a permanent FAIL_TO_PASS/PASS_TO_PASS instance in our own repo. Track two numbers: resolve rate and **submitted precision** (the agent may abstain instead of submitting a guess — a third-party run using aggressive abstention reported 5 submitted / 5 resolved on Verified **[snippet, unverified]**, which illustrates the precision-vs-coverage trade we want to control explicitly).
- **Correctness claim:** The harness's grading *is* measurement (test-pass based) — that's its value. Headline leaderboard percentages remain model/config-dependent and say nothing about correctness beyond the benchmark's own tests.

---

## 3. Property-based testing (invariants as executable spec)

### 3.1 Hypothesis — HypothesisWorks/hypothesis
- **URL:** https://github.com/HypothesisWorks/hypothesis
- **Stars:** 9,039 · **License:** GitHub detection reports **"Other (NOASSERTION)"**; a `LICENSE.txt` is present in the repo root — *read it before relying on terms* (the fetched page did not display the license text) · **Created:** 2013-03-10 · 17,905 commits, 1,009 releases; commits dated 2026-07-28 → 2026-08-05 seen in search results **[snippet]** → actively maintained
- **What it is:** The reference property-based testing library for Python: declare strategies + invariants (`@given`), it generates hundreds of cases including edge cases, and **shrinks failures to the minimal counterexample**. Includes stateful (rule-based state machine) testing. High-value property patterns: round-trip, invariant preservation, idempotence, oracle-vs-reference, metamorphic relations.
- **Runtime:** `pip install hypothesis`; pure Python. **Fits the box trivially.** CPU cost is bounded by `max_examples` (run 50–100 per PR, 1000+ nightly).

### 3.2 fast-check — dubzzz/fast-check
- **URL:** https://github.com/dubzzz/fast-check
- **Stars:** 5,177 · **License:** MIT · **Created:** 2017-10-30 · **Current commit:** `f5d53b0` · 287 releases (no commit date rendered in fetch — activity date unverified)
- **What it is:** The dominant property-based testing framework for JS/TS (QuickCheck lineage): arbitraries, integrated shrinking, seed replay of minimal counterexamples, model-based testing of state machines/UIs, and async race-condition detection. Runner-agnostic (Jest/Vitest/Mocha/…). Trusted by Jest, fp-ts, Ramda etc.; has found real bugs in major libraries.
- **Runtime:** npm dev-dependency; **v5 requires Node ≥22.12 / ES2025** (v4 supports Node ≥12.17). **Fits the box trivially** (it's a test library; generation happens inside your test runs).
- **Correctness evidence:** "found bugs in jest/query-string" — documented project history, plausible and specific; still anecdotal rather than a controlled measurement.

**Why this stage matters for AI code:** example-based tests mostly catch bugs the author *thought of*. Properties are the cheapest way to make an AI (or human) state what must *always* hold — and a machine then attacks that claim with thousands of generated inputs. The properties themselves become the human-approved spec (see pipeline checkpoint B).

---

## 4. Mutation testing (does the test suite actually have teeth?)

Coverage tells you code *ran*; mutation score tells you a test would *notice if the code were wrong*. A surviving mutant is, mechanically, a bug class your suite cannot see — the single most direct "certification" signal available for test quality. Literature anchor: "Mutation testing in the wild" (Empirical Software Engineering 2022) catalogued 127 tools **[snippet]**. Real-world illustration from an actual repo PR: **88% line coverage hid assertion gaps that mutation testing exposed at a 63% mutation score** **[snippet — ha-pylontech-mqtt PR #79]**; another project dogfooded its suite to 96.2% mutation score, with surviving equivalent mutants enumerated and justified **[snippet — gdmutant]**. These are anecdotes, but they're the right shape of evidence: mutation score is a *measurement about your tests*, not a vendor claim.

### 4.1 mutmut — boxed/mutmut (Python)
- **URL:** https://github.com/boxed/mutmut
- **Stars:** 1,466 · **License:** BSD-3-Clause · **Created:** 2016-11-13 · **Current commit:** `14a7230` (no activity date rendered in fetch — unverified; 62 tags, mutmut 3.x current)
- **What it is:** Python mutation testing with an incremental, resumable run model ("remembers work done"), coverage-guided test selection per mutant, interactive browse/apply UI, and optional **type-checker filtering of invalid mutants (mypy/pyrefly)** to cut noise.
- **Runtime:** `pip install mutmut`; **requires `os.fork`** (POSIX — fine on Linux; Windows needs WSL). Can need a Rust toolchain for libcst on platforms without prebuilt wheels (x86_64 Linux has wheels).
- **Fits the box?** **Yes, scoped**: mutation runs are CPU-bound (suite re-run per mutant). Scope to changed modules (`mutmut run "pkg.module*"`), enable coverage filtering, run full sweeps nightly. Known hazard from the field: version upgrades have silently broken mutant selection in at least one real project (mutmut 3.3.1→3.7.0 trampoline change) **[snippet]** — pin the version and sanity-check that a hand-made mutant is actually selected/killed before trusting a score.

### 4.2 StrykerJS — stryker-mutator/stryker-js (JS/TS)
- **URL:** https://github.com/stryker-mutator/stryker-js
- **Stars:** 3,164 · **License:** Apache-2.0 · **Created:** 2016-02-12 · **Current commit:** `f2a49ff` · org page showed the repo updated 2026-07-17 → active; 86 releases
- **What it is:** The maintained mutation-testing framework for JS/TS: `@stryker-mutator/core` + one runner plugin (Jest, Vitest, Mocha, Jasmine, Karma…), TypeScript checker plugin, thresholds (`high/low/break`) that can fail a build, incremental mode. Field guidance seen in the wild: run it **out-of-band/advisory first** (nightly + changed-files PR runs), ≥80% mutation score on critical logic **[snippet]**.
- **Runtime:** Node; re-runs the suite per mutant — the heaviest tool here per line of code. **On 2 CPUs: cap concurrency to 1–2, use incremental mode, scope `mutate` to changed files.** Caveat: no dedicated `node:test` runner — the command runner re-runs *all* tests per mutant (slow) **[snippet]**.

### 4.3 cargo-mutants — sourcefrog/cargo-mutants (Rust)
- **URL:** https://github.com/sourcefrog/cargo-mutants
- **Stars:** 1,323 · **License:** MIT · **Created:** 2021-09-08 · **Current commit:** `9b09f6c` · README (Aug 2026) self-describes as "semi-actively-maintained spare time project… releases every few months at worst" — believable, refreshingly honest
- **What it is:** Rust mutation testing whose signature mutant replaces a whole function body with a default constant ("would any test notice if this function did nothing?"). Supports `--in-diff` (mutate only changed regions), sharding, nextest, `#[mutants::skip]`.
- **Runtime:** `cargo install --locked cargo-mutants` or release binaries/binstall. Cost dominated by Rust compilation. **Fits the box for small/medium crates with `--in-diff`.**

---

## 5. Adversarial review & test generation

### 5.1 PR-Agent — The-PR-Agent/pr-agent
- **URL:** https://github.com/The-PR-Agent/pr-agent
- **Stars:** 13,253 · **License:** MIT · **Created:** 2023-07-05 · **Current commit:** `14540fa` · commits dated 2026-09-04/05 seen in search results **[snippet]** → active. (Qodo donated the project to the community; this OSS repo is explicitly "not the Qodo free tier.")
- **What it is:** Self-hostable AI PR reviewer: `/review`, `/improve`, `/describe`, `/ask` as PR comments or CLI (`pip install pr-agent`). Each tool is a single LLM call (repo claim: ~30 s, low cost — plausible, **unverified** by me). Works via GitHub Action, CLI, Docker, webhooks; GitHub/GitLab/Bitbucket/Azure/Gitea; any LiteLLM model including local Ollama. Self-hosted OSS sends code only to *your* configured LLM provider.
- **Fits the box?** **Yes** — Python CLI/Action; the LLM is the only heavy part and it's remote (or a small local model). Role in pipeline: the **adversarial second reviewer** — a different model than the generator, briefed to attack the diff, not praise it.

### 5.2 Qodo Cover — qodo-ai/qodo-cover — **SKIP (pattern only)**
- **URL:** https://github.com/qodo-ai/qodo-cover
- **Stars:** 5,659 · **License:** **AGPL-3.0** · **Created:** 2024-05-18 · **Current commit:** `adcf55b`
- **What it is:** Coverage-guided test generation loop: run suite → parse Cobertura coverage → LLM writes tests for uncovered lines → keep only tests that pass and raise coverage → iterate to a target (e.g. 70–80%, ≤N iterations). Supports Python/Go/Java; LiteLLM models; record/replay of LLM responses.
- **Why skip:** README (2025-06-15): **"This repository is no longer maintained."** Plus AGPL-3.0. **Adapt the loop** (it's ~4 components: test runner, coverage parser, prompt builder, validator) inside our own harness rather than adopting dead code. Key design rule worth stealing verbatim-in-spirit: *generated tests are committed only if they pass against the real test command* — "commit only what verifies."

---

## 6. Static / type checks

### 6.1 Semgrep — semgrep/semgrep
- **URL:** https://github.com/semgrep/semgrep
- **Stars:** 16,852 · **License:** **LGPL-2.1** (Community Edition) · **Created:** 2019-12-13 · **Current commit:** `bcaca11` · 346 releases → very active
- **What it is:** Pattern-based static analysis for 30+ languages; rules look like source code (`$X == $X`); 2,000+ community registry rules (security, correctness, secrets); runs locally by default (code never uploaded); ships an **MCP server** so coding agents can run scans and even draft rules (`semgrep mcp`).
- **Honesty note (from its own README):** CE analyzes only within a single function/file — cross-file dataflow, the Pro engine, and the big proprietary rule packs are the **paid platform**. The README's platform percentages (e.g. "+250% true positives", "97% agreement" for its AI triage) are **vendor marketing for the paid tier** — not evidence about the OSS tool.
- **Fits the box?** **Yes** — `pip install semgrep`, seconds-to-minutes per scan, diff-aware CI mode (only findings introduced by the change). Pair with the language-native gates that need no repo adoption: `mypy`/`pyrefly`, `ruff` (Python), `tsc --noEmit`, `eslint` (TS) — mutmut can even reuse mypy output to filter invalid mutants (§4.1).

---

## 7. Ranked shortlist

### ADOPT (install and use)
| Tool | One-line reason |
|---|---|
| **mini-swe-agent** | Lightest credible generation loop (bash-only, inspectable trajectories, bubblewrap/docker sandbox) — box just orchestrates, LLM is remote. |
| **Hypothesis** (Python) | Invariants + shrinking turn "AI wrote it" into "machine attacked the spec 1,000 ways and failed to break it." Trivial footprint. |
| **fast-check** (JS/TS) | Same property-based role as Hypothesis for TS/JS, incl. model-based and race testing. |
| **PR-Agent** | Self-hosted adversarial reviewer on a *different* model than the generator; MIT; CLI or Action. |
| **Semgrep CE** | Fast, local, diff-aware static gate (+ MCP hook for agents); just don't mistake CE for the paid platform. |
| **mutmut** (Python) / **StrykerJS** (TS) / **cargo-mutants** (Rust) | Per-language mutation gates — the only tools that measure whether tests would catch a wrong line; scope to changed files on 2 CPUs. |

### ADAPT (steal the design, not the dependency)
| Source | One-line reason |
|---|---|
| **SWE-bench** | Adopt FAIL_TO_PASS/PASS_TO_PASS gating + a growing local regression pack; the full harness wants 120 GB/16 GB/8 cores — run heavy evals off-box (sb-cli/Modal). |
| **Agentless** | Fixed localize→reproduce→repair→validate pipeline beats agent wander; code is dormant (2024), so implement the shape inside mini-swe-agent runs. |
| **Qodo Cover** | Coverage-guided "generate tests, keep only what passes and raises coverage" loop is right; repo is unmaintained + AGPL — reimplement the ~4 components. |
| **SWE-agent** | Upstream itself says use mini; only its multi-attempt + review-and-pick idea is worth carrying over. |
| **OpenHands** | Sandbox-isolation and event-stream patterns are good; the platform is far too heavy for this box. |

### SKIP
| Tool | One-line reason |
|---|---|
| **Qodo Cover (code)** | Unmaintained since 2025-06-15, AGPL-3.0. |
| **Agentless (code)** | Dormant research artifact; superseded models/prompts. |
| **OpenHands (install)** | Control-plane stack + Docker sandboxes won't fit 2-CPU/7 GB alongside real work. |
| **Full SWE-bench harness (on-box)** | Resource requirements exceed the box by ~an order of magnitude. |

---

## 8. Proposed verification pipeline ("AI writes, machinery judges, human spot-certifies")

Design rule: **no stage may pass on an LLM's say-so.** Every gate is either a deterministic tool or a *different* model in an adversarial role; the human spends their 20–30% only where judgment is irreplaceable — the spec, the invariants, and triage of what machines cannot classify.

```
        ┌──────────────────────── HUMAN (20–30% of effort) ───────────────────────┐
        │  A. approve spec + acceptance tests      B. approve properties          │
        │  C. triage surviving mutants             D. final sign-off on flagged   │
        │                                            files only                     │
        └──────────────────────────────────────────────────────────────────────────┘
STAGE 0  Contract      Task spec + named acceptance tests (FAIL_TO_PASS set) and
                       regression set (PASS_TO_PASS).            → Human gate A
STAGE 1  Reproduce     Agent must first produce a test that FAILS on the current
                       code for the reported bug (Agentless lesson: never patch
                       what you cannot reproduce). No failing repro → abstain.
STAGE 2  Generate      mini-swe-agent, sandboxed (bubblewrap/Docker, no network
                       except the LLM API), Agentless-shaped: localize narrowly,
                       sample up to K candidate patches. Full trajectory logged.
STAGE 3  Hard gates    (deterministic, in order, all must pass)
                         · compile + typecheck (mypy/tsc/cargo check)
                         · lint (ruff/eslint) + Semgrep CE (diff-aware)
                         · FAIL_TO_PASS tests now pass; PASS_TO_PASS still pass
                         · property tests: Hypothesis / fast-check invariants
                       Any failure feeds back to Stage 2 (bounded retries, e.g. 3);
                       exhausted budget → ABSTAIN with evidence pack, no guess shipped.
STAGE 4  Adversary     A different model reviews the diff via self-hosted PR-Agent
                       (/review + /improve), briefed to find counterexamples,
                       boundary cases, and spec violations. Every finding must be
                       fixed or explicitly waived with a written reason.
STAGE 5  Teeth check   Mutation testing scoped to changed files (mutmut /
                       StrykerJS / cargo-mutants), coverage-filtered; target
                       ≥80% mutation score on critical modules (field-derived
                       threshold, tune locally).                → Human gate C
STAGE 6  Certify       Evidence pack assembled automatically: spec, repro test,
                       gate results, property list, adversarial findings+waivers,
                       mutation report, full trajectory.        → Human gate D
STAGE 7  Learn         The fixed bug joins the local regression pack as a new
                       FAIL_TO_PASS/PASS_TO_PASS instance (SWE-bench pattern).
                       Pipeline metrics tracked over time: resolve rate, abstain
                       rate, submitted precision, escaped-defect count.
```

### What the human actually checks (≈20–30% of total effort)
- **Gate A — spec & acceptance tests (before any code, ~10 min/task):** Is this the right problem? Are the named acceptance tests the *real* contract? This is the highest-leverage human minute in the system — every later stage enforces this decision mechanically.
- **Gate B — properties/invariants (~5–10 min):** Approve the Hypothesis/fast-check properties the AI proposes (round-trip? conservation of money? idempotence?). Approving a property = writing spec that a machine then attacks with thousands of cases. Humans are good at "yes, that must always hold"; machines are good at trying to break it.
- **Gate C — surviving-mutant triage (~5 min):** Each survivor is one of: missing test (AI writes it, loop back), equivalent mutant (waive with reason), or actual bug (fix). Only humans can reliably tell "equivalent" from "real gap."
- **Gate D — flagged-file sign-off:** Human reads the *evidence pack* for every change, but reads raw diffs only for files the machinery flags (survivors nearby, adversarial findings, waived items, security-sensitive paths). Low-risk, all-green changes can merge on the pack alone.

### Why this can plausibly exceed unaided-human reliability
Not because the AI is smarter — because the *oracle* is stronger than either party's eyeballs: a failing reproduction before the fix exists, thousands of generated property cases, a test suite whose teeth are themselves measured by mutation score, an adversarial second model, and an abstention path that converts "confidently wrong" into "explicitly stuck." The honest ceiling: **the pipeline certifies "passes this spec, these properties, and this measured-strength suite" — never "correct" in the abstract.** Weak specs still yield weak guarantees; that's exactly why the human's 20–30% is concentrated at Gates A and B.

### Box-fit notes (2 CPU / ~7 GB)
- Generation: mini-swe-agent orchestration is negligible; keep sandbox to bubblewrap or a single Docker container at a time.
- Stage 3 test runs: cap parallelism (pytest `-p no:cacheprovider`, test-runner workers ≤2).
- Stage 5 is the CPU hog: changed-files scope per change (`mutmut run "mod*"`, Stryker `--incremental`, `cargo mutants --in-diff`), full sweep nightly; pin tool versions and smoke-test that a hand-planted mutant is caught before trusting any score.
- Heavy benchmark runs (SWE-bench proper) belong off-box (sb-cli/Modal) or as a tiny local subset.

---

## 9. Sources (all opened and read 2026-10-04)
- https://github.com/SWE-agent/mini-swe-agent · https://github.com/SWE-agent/SWE-agent
- https://github.com/OpenAutoCoder/Agentless · https://github.com/OpenHands/OpenHands
- https://github.com/SWE-bench/SWE-bench
- https://github.com/HypothesisWorks/hypothesis · https://github.com/dubzzz/fast-check
- https://github.com/boxed/mutmut · https://github.com/stryker-mutator/stryker-js · https://github.com/sourcefrog/cargo-mutants
- https://github.com/The-PR-Agent/pr-agent · https://github.com/qodo-ai/qodo-cover
- https://github.com/semgrep/semgrep
- Search-snippet-only items (marked [snippet] inline): SWE-agent/mini commit dating cards, mutmut version-regression report, Stryker field guidance, mutation-testing field anecdotes (88%-coverage/63%-mutation PR; 96.2% dogfood), EMSE-2022 tool census, abstention-run result. These were **not** page-verified and should be re-checked before being quoted elsewhere.
