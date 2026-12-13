# Architecture

```
question ──► deterministic solvers (exactly-decidable shapes, provenance solver:<name>)
         └─► both backends independently (Verdict :8080, Laya :8090; /v1/systemone)
               └─► permutation averaging (option relabelling)
                     └─► temperature calibration (per backend × question type)
                           └─► learned stacking weights
                                 └─► split-conformal gate + certified probability floor
                                       ├─► singleton set & above floor ──► DECIDE
                                       └─► otherwise ──► ABSTAIN (escalate)
both backends down ──► jev_fallback.c (labelled c-fallback heuristic)
```

- **Backends are third-party and external.** This repo contains no model code or weights; it speaks HTTP to servers the operator runs under upstream licenses.
- **Calibration artifacts are generated, not shipped.** `make_validation_set*.py` → `sweep*.py` → `analyze*.py` produces `calibration*.json` locally; `consensus.py` loads the newest available and falls back to the v1 policy without one.
- **Excluded by design:** ONNX serving mirrors of upstream engines, hosted-API evaluation harnesses, raw decision logs, and all lab data. The research reports in `docs/research/` describe the evidence base and known ceilings.
- **Drift rule:** any change of backend, checkpoint, quantization, or question distribution invalidates calibration — regenerate, re-sweep, refit.
