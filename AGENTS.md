# AGENTS.md

Guidance for coding agents working in this repository.

- Own code/docs: everything here, Apache-2.0. Third-party and NOT included: Verdict/OpenJev, Laya (Convai Innovations), any model weights/ONNX exports, and any hosted decision API. Never vendor or relicense them; integrate via the `/v1/systemone` HTTP contract only.
- Never commit datasets, sweep results, calibration JSON, decision logs, weights, `.env`, or keys. Keys come from `JEVLAB_VERDICT_KEY` / `JEVLAB_LAYA_KEY` environment variables.
- Calibration discipline: fit on the calibration split only, report on the untouched test split; never tune thresholds on test data. Abstention is a first-class outcome — never lower the certified floor to raise raw accuracy.
- No invented numbers in docs: every figure must trace to a generated artifact or a cited source in `docs/research/`.
- Verify with `python3 -m py_compile *.py solvers/*.py` before committing. Live sweeps need the user's own local backends.
