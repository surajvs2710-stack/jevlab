# GitHub JEV / local judge-model ecosystem — verified research

**Date:** 2026-10-04 · **Method:** every repo below was opened on its GitHub page (or HF model page, where noted); all star/fork/commit/license figures are as displayed on that page. Anything not seen on a page is labelled as such.

**Verification gap, stated plainly:** the GitHub repo pages as rendered expose *Created* date, commit count, release count and current commit SHA, but **no last-commit date**. I therefore do not report last-commit dates; activity is proxied by commit/release counts and README changelog recency. No dates were invented.

**Our reference stack for fit:** Verdict on 127.0.0.1:8080 (model name `verdict-1.4`), Laya on 127.0.0.1:8090 (checkpoint `convaiinnovations/laya`), policy layer `consensus.py` policy v3 (permutation-averaged calibrated probabilities, conformal gating at 90% target, certified floor 0.60, catastrophic-blindness exclusions). Box: 2 CPU / ~7 GB RAM, CPU-only inference.

---

## Ranked shortlist

### ADOPT (core — already in our stack; track upgrades)

| Repo | One-line reason |
|---|---|
| **NandhaKishorM/laya** | Already our Laya; actively released (0.3.x), Apache-2.0, CPU-supported — keep tracking upstream. |
| **razorback16/openjev** | Already our serving layer for verdict-1.4 + laya-1.0; CPU mode documented; Apache-2.0. |
| **Heman10x-NGU/Verdict-open-jev** | Already our Verdict model (151M, CPU ONNX); keep — but license stays UNVERIFIED (below). |

### ADAPT (take the idea/feature, not necessarily the dependency)

| Repo / source | One-line reason |
|---|---|
| **Laya `fit_abstention_thresholds` + `fit_binning_map`** (in NandhaKishorM/laya) | Per-option-count abstention thresholds + histogram-binning recalibration map directly onto our conformal-gating policy layer. |
| **Heman10x-NGU/openJev-verdict-2.0** | Dual-channel calibration + dedicated confidence head (ECE 0.0144) + symmetric Permutation-KL are the strongest calibration ideas in the ecosystem; weights are Git-LFS-only and license is NOASSERTION, so adapt ideas, don't adopt the artifact yet. |
| **jaredpalmer/kev** | Native `POST /v1/systemone/permute` endpoint (option-order permutation averaging built into the server) and the `KEV_DATE_FACTS` day-count injection trick are directly adoptable patterns for consensus.py; Kev itself is not adoptable on this box (below). |
| **Shalimov04/open-jev** | Task-distillation recipe (LLM teacher → ~140M mmBERT student, `logits/T + b` per-class calibration bias fitted on ~500 gold labels) is a cheap, CPU-only way to build fixed-task classifiers and to sharpen calibration; repo is 0-star/immature — adapt the technique, not the dependency. |
| **deepanwadhwa/OpenDecision** | Its optional **DeBERTa-v3-large** zero-shot backend is a genuinely different backbone from our ModernBERT pair — the best candidate for a *diverse* third voter; developer-preview, self-declared uncalibrated scores, Apache-2.0. Evaluate on held-out data before any trust. |
| **bab321-AI/laya** | Node/TS ONNX-Runtime port of Laya (~140 ms for 3 questions warm, ~2 GB RAM, CPU provider) — candidate faster Laya runtime; 1 star / 17 commits, so evaluate in isolation first. |
| **jevkit lint rules** (from ariel-frischer/jevkit) | Its 20 offline lint rules (e.g. single-option choice, criteria restating the label) are cheap pre-flight checks to reimplement in consensus.py; the CLI itself is a remote-API client (skip tier). |

### SKIP (for this box / purpose)

| Repo | One-line reason |
|---|---|
| **mizorewww/laya-mlx** | Apple Silicon only (macOS 14+, MLX); cannot run on our Linux box. (Its README carries one warning we should heed — see Notes.) |
| **ariel-frischer/jevkit** | Rust CLI for TypeSafe's **hosted paid remote** Jev API; not a local model. |
| **TianyuCodings/NanoJev** | Qwen3-0.6B checkpoint trained only on game tasks (ViZDoom/Maze/Snake); serve docs assume CUDA; not a general text judge without retraining. |
| **bespokelabsai/nimble** | 9B model; Linux path requires an NVIDIA BF16 GPU and ~18 GB of weights; no LICENSE visible on the repo page. |
| **daseinlabs/open-jev** | Gemma 3 4B; ~8 GB weights at 16-bit and float32 CPU runs need more RAM than we have. |

---

## Per-repo detail (page-verified)

### 1. Heman10x-NGU/Verdict-open-jev — our Verdict
- **URL:** https://github.com/Heman10x-NGU/Verdict-open-jev
- **Page shows:** 111 stars, 14 forks, 1 watcher, 26 commits, created 2026-09-17T18:01:41Z, current commit `30f15564821626ca5c1ad5b2638c4eb7078787dd`.
- **License:** GitHub detects **Other (NOASSERTION)**; a `LICENSE` file exists in the root; the README badge claims Apache-2.0. → **UNVERIFIED** (see license section).
- **What it does:** 151M ModernBERT-base + GLiClass head (base `knowledgator/gliclass-modern-base-v2.0`), RLCD-trained, explicit `__insufficient_evidence__` abstention slot, up to 24 options, ONNX `model.onnx` with CPUExecutionProvider. v1.4 inference fixes: calibrator auto-load + per-option-count temperatures, NLI templating ("It is {description}"), 512-token cap.
- **Author-reported results (their page, not independently verified):** 48.07% on the TypeSafe external eval in their E9 vs 88.43% DiffusionGemma-26B / 90.80% TypeSafe Jev; option-order flip rate 3–4.5%.
- **Fit:** already running on :8080; 151M encoder is comfortably within 2 CPU / 7 GB.

### 2. razorback16/openjev — our serving layer
- **URL:** https://github.com/razorback16/openjev
- **Page shows:** 594 stars, 47 forks, 3 watchers, 54 commits, created 2026-09-18T09:15:33Z, **Apache License 2.0** (GitHub-detected).
- **What it does:** Jev-compatible server. DiffusionGemma 26B-A4B via vLLM (needs NVIDIA GPU ≥24 GB) or MLX (Apple silicon ~16 GB); encoder containers `laya-1.0` (421M) and `verdict-1.4` (151M) run on PyTorch GPU **or CPU** (`OPENJEV_DEVICE=cpu`); routing via `OPENJEV_MODEL_ROUTES` on :8080.
- **Fit caveats seen on the page:** OpenJev **strips Verdict's "insufficient evidence" option and renormalizes**; Laya probabilities are rounded to 4 dp; encoders are text-only.
- **Fit:** already our serving layer (`the upstream Verdict server start script`, `start-laya.sh`). The insufficient-evidence stripping matters if anything downstream expects Verdict's native abstention slot through :8080; our policy layer's own conformal gating is independent of it.

### 3. NandhaKishorM/laya — our Laya
- **URL:** https://github.com/NandhaKishorM/laya
- **Page shows:** 30,440 stars, 2,658 forks, 116 watchers, 1,362 commits, 29 releases, created 2026-09-18T04:46:33Z, **Apache-2.0 detected**. PyPI `laya`, latest version referenced 0.3.26.
- **What it does:** Router over three checkpoints — `convaiinnovations/laya` (ModernBERT-large 421M, 512 ctx), `laya-multilingual` (mmBERT-base 322M, 1024, `max_len` up to 8192), `laya-typed-decisions` (421M, 1024). `laya[serve]` Jev-compatible HTTP server, `laya[onnx]`, `min_confidence` abstention gating, `fit_abstention_thresholds` per option-count, histogram-binning recalibration (`fit_binning_map`). CPU-only PyTorch installs supported.
- **HF page (https://huggingface.co/convaiinnovations/laya, opened):** English checkpoint ~808 MB download; `Router(preload=True)` latency quoted as 32.8 ms (GPU) / 193–464 ms (CPU); the Router keeps two checkpoints resident by default (memory implication ~1.5 GB for english+multilingual). The HF page records the checkpoint family and the 0.766 (fine-tuned typed-decisions) vs 0.362 (base English) author-reported accuracy. **The HF card text I could read did not show a license line** — the Apache-2.0 attribution for the weights rests on the GitHub repo detection plus the third-party intake below.
- **Fit:** already running on :8090; CPU path is upstream-supported.

### 4. Heman10x-NGU/openJev-verdict-2.0 — Verdict 2.0
- **URL:** https://github.com/Heman10x-NGU/openJev-verdict-2.0
- **Page shows:** 293 stars, 44 forks, 4 watchers, 25 commits, created 2026-09-19T12:14:46Z, license **Other (NOASSERTION)**; README text states "License: Apache 2.0".
- **What it does:** 149.6M; dual-channel calibration (distribution head + confidence head; confidence-head ECE 0.0144 claimed), selective classification, symmetric Permutation-KL training (flip rate 4.76% vs Kev 7.41%, author-reported). Author-reported 77.10% on LocalLLaMA/typed-decisions vs Laya 76.60% / TypeSafe Jev 72.70%.
- **Fit caveat:** weights exist only as a Git LFS pointer (`artifacts/verdict2-base/model.pt`) — no clean HF release yet. Adapt the calibration architecture; don't adopt the artifact.

### 5. jaredpalmer/kev — the strongest API-pattern reference
- **URL:** https://github.com/jaredpalmer/kev
- **Page shows:** 8,366 stars, 547 forks, 29 watchers, 333 commits, 3 releases, created 2026-09-17T20:49:39Z, **Apache License 2.0** (GitHub-detected).
- **What it does:** Jev-like decision-model family on Qwen3.5/3.8 (0.8B / 4B / 9B / 27B), API-compatible with TypeSafe System One; each checkpoint ships a fitted temperature. Server endpoints include `POST /v1/systemone/permute` (one Choice question under `n_perm` 1–64 option orders, default 6) and `/separate`. `KEV_DATE_FACTS=1` appends computed day-counts between dates found in the state. Confidence formulas match TypeSafe's reference adapter.
- **Author-reported held-out "Decision Index":** Kev-0.8B 23.3, Kev-4B 38.0, Kev-9B 41.0, Kev-27B 52.3, hosted Jev 54.0.
- **Runtime as documented:** CUDA/ROCm or Apple-Silicon MLX ("Runs on: CUDA — L4, any 4 GB GPU" for the 0.8B). **No CPU serving path is documented on the page** → Kev-0.8B on our 2-CPU Linux box is unverified, and its held-out index (23.3) is weak. Adapt its server patterns; do not adopt as a voter without a local CPU benchmark.

### 6. Knowledgator/GLiClass — Verdict's upstream
- **URL:** https://github.com/Knowledgator/GLiClass
- **Page shows:** 550 stars, 43 forks, 4 watchers, 176 commits, 3 releases, created 2024-06-02T11:02:17Z, **Apache-2.0**. This is the oldest, most established repo in the set.
- **What it does:** upstream GLiClass zero-shot classifier (`pip install gliclass`); Verdict's base checkpoint derives from it. Ray Serve production serving. Outputs are uncalibrated — a calibration layer (which our consensus.py already is) is required.
- **Fit:** reference/upstream only; already embodied in Verdict.

### 7. deepanwadhwa/OpenDecision — diverse-third-voter candidate
- **URL:** https://github.com/deepanwadhwa/OpenDecision
- **Page shows:** 58 stars, 3 forks, 0 watchers, 18 commits, 2 releases, created 2026-09-17T21:28:58Z, **Apache License 2.0** (GitHub-detected). v0.1.2 developer preview.
- **What it does:** Jev-like semantic decision engine (Choice/Noul/Score/Relation) with a TypeSafe-compatible `POST /v1/systemone` endpoint. Default backend `MoritzLaurer/ModernBERT-large-zeroshot-v2.0`; optional backend `MoritzLaurer/deberta-v3-large-zeroshot-v2.0`. Python 3.13+. Its own README warns: "Treat the model scores as uncalibrated."
- **Fit:** encoder-class (~400M), CPU-plausible on our box. The DeBERTa backend is the interesting one — a different backbone lineage from our ModernBERT pair, so its errors are likelier to be independent. Hold-out evaluation required before any policy weight.

### 8. Shalimov04/open-jev — distillation recipe
- **URL:** https://github.com/Shalimov04/open-jev
- **Page shows:** 0 stars, 0 forks, 52 commits, 1 release, created 2026-09-20T09:22:09Z, **MIT License** (GitHub-detected).
- **What it does:** turns one prompt/task (YAML) into a small calibrated classifier: a local LLM teacher labels a few thousand examples with soft labels, distilled into a ~140M mmBERT student, calibrated on a held-out split (`logits / T + b`), served at `/v1/systemone`. Tests run on CPU in under a minute. Their headline finding: 500 gold labels buy more as a per-class calibration bias than as training signal.
- **Fit:** students are ~140M encoders — CPU-friendly. Zero adoption so far; adapt the technique for recurring fixed decision types, don't depend on the code.

### 9. bab321-AI/laya — ONNX Laya port (speed candidate)
- **URL:** https://github.com/bab321-AI/laya
- **Page shows (per earlier verification):** 1 star, 0 forks, 17 commits, created 2026-09-24T01:33:15Z, MIT, marked as a fork.
- **What it does:** Node/TS ONNX Runtime port of Laya (`@receptron/laya`); fp32 ONNX ~1.7 GB, ~2 GB RAM, ~140 ms for 3 questions warm on Apple-silicon CPU; CPU execution provider.
- **Fit:** plausible faster Laya runtime on our box; near-zero adoption — benchmark in isolation before considering as a serving swap.

### 10. ariel-frischer/jevkit — remote-API client (skip)
- **URL:** https://github.com/ariel-frischer/jevkit
- **Page shows:** 3 stars, 1 fork, 119 commits, 5 releases, created 2026-09-18T21:07:55Z, MIT.
- **What it does:** Rust CLI for TypeSafe's **hosted** Jev API, with 20 offline lint rules for question quality. Not a local model — our opt-in remote path already covers this via Codiv. Only the lint-rule idea is worth taking. (Distinct from the defunct local jevkit previously removed alongside Hermes.)

### 11. mizorewww/laya-mlx — Apple-only (skip, one warning to keep)
- **URL:** https://github.com/mizorewww/laya-mlx
- **Page shows:** 6,735 stars, 536 forks, 21 watchers, 7 commits, 1 release, created 2026-09-19T13:50:26Z, Apache-2.0.
- **What it does:** MLX port of Laya — **Apple Silicon only** (macOS 14+, Python 3.11+); 13.4 ms P50 quoted on M3 Max. Not usable on our Linux box.
- **Warning carried in its README (worth checking in our serving path):** fitted calibration temperatures in upstream Laya are clamped to [0.5, 5.0] because the shipped `choice:11+` bucket is 0.1006 — which would sharpen logits ~10× and report a coin flip as near-certainty. Our consensus.py fits its own shrunk temperature, but if the server pre-applies its calibration, double-calibration is possible; worth a one-time check of what :8090 returns for an 11+-option choice question.

### 12. TianyuCodings/NanoJev — game-trained (skip)
- **URL:** https://github.com/TianyuCodings/NanoJev
- **Page shows:** 2,485 stars, 255 forks, 12 watchers, 40 commits, 0 releases, created 2026-09-17T16:08:30Z, **MIT License** (GitHub-detected).
- **What it does:** Qwen3-0.6B with decision heads; parallel decisions over 2–255 candidates, zero output-token decoding; public weights (`C-Tianyu/NanoJev`, tag `unified-games-v1`). The released checkpoint is trained on game tasks (ViZDoom/Maze/Snake); the documented serve command is "in a CUDA environment".
- **Fit:** not a general text judge as released; skip. (Architecture reference only.)

### 13. bespokelabsai/nimble — too big, license not shown (skip)
- **URL:** https://github.com/bespokelabsai/nimble
- **Page shows:** 2,038 stars, 159 forks, 8 watchers, 10 commits, 0 releases, created 2026-09-18T09:07:48Z. **No license line and no LICENSE file in the root listing** → license unverified from the page.
- **What it does:** open-Jev recipe (data, model, training) around a Qwen3.5-9B LoRA; typed decisions in one forward pass. Linux path: NVIDIA GPU with BF16; weights ~18 GB unquantized.
- **Fit:** cannot run on 2 CPU / 7 GB. Skip; its contrastive data-curation methodology is reference material only.

### 14. daseinlabs/open-jev — 4B decoder (skip)
- **URL:** https://github.com/daseinlabs/open-jev
- **Page shows:** 123 stars, 25 forks, 1 watcher, 16 commits, 0 releases, created 2026-09-17T06:22:35Z, **MIT License** (GitHub-detected).
- **What it does:** one-pass option scoring with a local Gemma 3 4B (MLX on Apple silicon; PyTorch on Linux/Windows, CPU supported); TypeSafe-compatible `/v1/systemone`. README notes the 4B weights need ~8 GB at 16-bit and "CPU runs use float32 and need more RAM"; its own comparison table shows zero-shot Gemma over-confident (p=1.00, confidence 1.00) vs Jev.
- **Fit:** too heavy/slow for 2 CPU / 7 GB as a voter. Skip.

---

## Verdict license — resolution attempt

**Status: still UNVERIFIED.** Evidence gathered from pages actually opened:

- The repo page for `Heman10x-NGU/Verdict-open-jev` shows GitHub's license detection as **Other (NOASSERTION)** while the README badge claims Apache-2.0, and a `LICENSE` file exists in the repo root.
- A third-party intake I opened (`wuyoscar/jev-skill`, `skills/jev/references/intake-2026-09-22.md`, checked at the same revision `30f15564`) independently records: "NOASSERTION … README declares Apache-2.0; GitHub license detection is NOASSERTION, so consult LICENSE", and notes GitHub NOASSERTION means the detector did not identify a standard license — it does **not** mean reuse is unrestricted.
- `razorback16/openjev`'s README asserts Verdict is Apache-2.0 (weights and code) — that is a downstream project's claim, not Verdict's own file.
- The `LICENSE` file's text itself was never readable through the pages I could open (no verbatim link to it was exposed), so I cannot confirm whether it is stock Apache-2.0 or Apache-2.0 with modifications.

**Bottom line:** badge + author claim say Apache-2.0; GitHub's detector disagrees (NOASSERTION). Until someone reads the root `LICENSE` text, treat Verdict's license as unverified — do not rely on Apache-2.0 terms commercially. (The same NOASSERTION pattern appears on `openJev-verdict-2.0`, whose README also claims Apache 2.0.)

For contrast, licenses cleanly detected on their repo pages: razorback16/openjev Apache-2.0, NandhaKishorM/laya Apache-2.0, jaredpalmer/kev Apache-2.0, deepanwadhwa/OpenDecision Apache-2.0, Knowledgator/GLiClass Apache-2.0; MIT: Shalimov04/open-jev, daseinlabs/open-jev, TianyuCodings/NanoJev, ariel-frischer/jevkit, bab321-AI/laya. bespokelabsai/nimble shows no license on its page.

## Other findings

- **No GitHub organisation named "OpenJev" was found.** The ecosystem is personal repos; `razorback16/openjev` is the flagship server and matches our local serving layer. There is an `openjev.ai` site, but no org account surfaced in GitHub search.
- **Leads recorded by the wuyoscar/jev-skill intake page (opened; I did not individually open these repos, so no star/date claims):** `ekzhang/openjev-sglang` (license not declared), `TheoLeeCJ/SemIf` (MIT), `zhengxuyu/litjev` (Apache-2.0, "probabilities not calibrated by default"), `rorshopping/jev-on-a-laptop` (NOASSERTION). The intake also records `convaiinnovations/laya` on HF as apache-2.0 with weight files present.
- **Diversity note for our ensemble:** Verdict (GLiClass/ModernBERT-base) and Laya (ModernBERT-large + RL head) share ModernBERT lineage, so their agreement is not independent evidence. The only page-verified, CPU-plausible, *different-lineage* voter found is OpenDecision's DeBERTa-v3-large backend (adapt tier, needs held-out evaluation and its own calibration before any trust).
- **Speed note:** the only page-verified faster-runtime candidates are `laya[onnx]` upstream and bab321-AI/laya (ONNX, ~140 ms/3 questions warm). Everything decoder-based (Kev ≥0.8B, NanoJev, daseinlabs 4B, Nimble 9B, DiffusionGemma 26B) is either GPU-documented only or too heavy for this box.
