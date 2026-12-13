# Contributing

By contributing you agree your contribution is licensed under Apache-2.0.

- Preserve split discipline: calibration fits never see the test split.
- No datasets, results, calibration JSON, logs, weights, credentials, or personal/business data in commits — generators and code only.
- Document any threshold/policy change with the measured basis; abstention must never be penalised.
- Run `python3 -m py_compile *.py solvers/*.py`.
- Do not vendor third-party model code or weights; integrate over HTTP.
