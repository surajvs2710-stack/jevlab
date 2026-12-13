# jevlab

Calibration, conformal gating, and evaluation lab for small local System-1 decision models — by Suraj Singh. Own code in this repository is Apache-2.0.

**What this is:** the policy/evaluation layer that sits *above* two third-party local decision backends (Verdict and Laya, both served behind a Jev-style `POST /v1/systemone` contract). It asks both backends independently, temperature-calibrates their probabilities, combines them with learned stacking weights and permutation averaging, and only certifies a decision when a split-conformal prediction set is a singleton **and** the combined top probability clears a floor — otherwise it abstains. Deterministic solvers answer exactly-decidable question shapes first, with provenance.

**What this is not:** it does not include, vendor, or relicense any model. Verdict/OpenJev and Laya (Convai Innovations) are third-party; obtain and run them under their own licenses/terms, then point this code at your local servers. Verdict's license was UNVERIFIED in the original lab notes (README badge vs GitHub NOASSERTION) — verify upstream before any commercial use. Laya is described upstream as Apache-2.0; re-verify for your use.

## Layout

| Path | Role |
|---|---|
| `consensus.py` | Consensus policy: solvers first, then permutation-averaged calibrated stacking + conformal gate + certified floor, else ABSTAIN; C fallback when both backends are down |
| `solvers/` | Deterministic solvers (arithmetic/ranking, ratio, constraint) for exactly-decidable shapes |
| `jev_fallback.c` | Zero-dependency deterministic C fallback (heuristic, labelled `c-fallback`, never presented as a model) |
| `make_validation_set*.py` | Generators for computed-ground-truth validation sets (v1/v2/v3) — labels are computed, never judged |
| `sweep*.py` | Dual-backend sweeps of a validation set (incl. permutation mode) |
| `analyze*.py` | Calibration fitting on a calibration split only; honest metrics on a held-out test split |
| `voter_sim.py` | Offline comparison of voter configurations |
| `registry.py` | Backend registry / health probe |
| `docs/research/` | Research reports (anti-hallucination, coding verification, RLM, Jev ecosystem) |

## Configuration

Backends default to loopback: Verdict `http://127.0.0.1:8080/v1/systemone`, Laya `http://127.0.0.1:8090/v1/systemone`. Bearer keys, if your servers require them, come from `JEVLAB_VERDICT_KEY` / `JEVLAB_LAYA_KEY` (default `local`). Decision log path: `JEVLAB_LOG`.

## Data policy (what is deliberately not here)

No datasets, sweep results, calibration JSON, decision logs, model weights, or ONNX exports are published. Generate your own: `make_validation_set3.py` builds a labelled set, `sweep2.py` runs it against your backends, `analyze3.py` fits `calibration3.json` (calibration split only, test split untouched). `consensus.py` prefers `calibration3.json`, then `calibration2.json`, and falls back to the v1 policy when neither exists. Calibration fitted on one machine/model pair does not transfer — refit on your own labelled data.

## Honest limitations

- Raw choice accuracy of the original backends on the lab's held-out set was modest (~0.42 for both; see `docs/research/research_anti_hallucination.md` for the measured figures and their basis). The value here is calibrated abstention, not raw accuracy.
- Agreement between two ModernBERT-family encoders is correlated evidence, not independent confirmation.
- Conformal coverage holds under exchangeability; drift (new question types, model swap, quantization) requires refitting.
- The C fallback is a transparent heuristic with fixed confidence — a labelled last resort, never a model substitute.

## License

Apache-2.0 for the code and docs in this repository — see [LICENSE](LICENSE). Third-party models/services keep their own licenses/terms and are not included.
