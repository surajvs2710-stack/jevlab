#!/usr/bin/env python3
"""Probe live health of every decision backend and emit the truthful registry.

Writes registry.json. Static facts (license, hardware,
limits) are asserted here; live fields (status, latency, last_ok) are probed.
Anything unverified is marked "unverified" — never guessed.
"""
import json
import os
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "registry.json")
CALIB = os.path.join(HERE, "calibration3.json")
CALIB_V1 = os.path.join(HERE, "calibration2.json")

STATIC = [
    {
        "id": "verdict",
        "name": "OpenJev / Verdict",
        "endpoint": "http://127.0.0.1:8080/v1/systemone",
        "model_identity": "verdict-1.4 (151M ModernBERT + GLiClass head)",
        "license": "UNVERIFIED — repo badge claims Apache-2.0, GitHub reports NOASSERTION; verify before commercial use",
        "hardware": "CPU, ~2 threads; CPU inference",
        "auth": "none (local loopback)",
        "limits": "local only; no rate limit observed",
        "served_by": "upstream Verdict server (not included)",
        "probe": {"path": "/v1/models", "model_field": "verdict-1.4"},
    },
    {
        "id": "laya",
        "name": "Laya",
        "endpoint": "http://127.0.0.1:8090/v1/systemone",
        "model_identity": "laya-rl-agent (ModernBERT-large encoder + 2-layer RL head, english checkpoint convaiinnovations/laya)",
        "license": "Apache-2.0 (checkpoint card; re-verify for commercial use)",
        "hardware": "CPU, 2 threads; ~808MB checkpoint; CPU inference",
        "auth": "none (local loopback)",
        "limits": "local only; ~1-5s per inference on 2 cores",
        "served_by": "upstream Laya server (not included)",
        "probe": {"path": "/health", "model_field": None},
    },
    {
        "id": "c-fallback",
        "name": "C deterministic fallback engine",
        "endpoint": "local binary ./jev_fallback (stdin/stdout JSON)",
        "model_identity": "not a model — compiled C heuristic (FNV-1a tie-break, keyword signals)",
        "license": "Apache-2.0 (this repository)",
        "hardware": "any; zero dependencies",
        "auth": "none",
        "limits": "heuristic only; fixed confidence 0.5; never a substitute for model judgement",
        "served_by": "always available on disk",
        "probe": {"path": None, "model_field": None},
    },
    {
        "id": "codiv",
        "name": "Codiv hosted (OPTIONAL, unconfigured)",
        "endpoint": "https://api.codiv.ai/v1/systemone",
        "model_identity": "openjev-latest (DiffusionGemma 26B-A4B) — UNVERIFIED",
        "license": "unverified",
        "hardware": "hosted",
        "auth": "CODIV_API_KEY (not set)",
        "limits": "UNVERIFIED — do not rely on unverified free-tier/token claims",
        "served_by": "n/a",
        "probe": {"path": None, "model_field": None},
    },
]


def probe_http(url, timeout=8.0):
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            body = r.read().decode()[:500]
        return {"status": "up", "http": r.status,
                "latency_ms": int((time.monotonic() - t0) * 1000),
                "body_hint": body[:120]}
    except Exception as e:
        return {"status": "down", "http": None,
                "latency_ms": int((time.monotonic() - t0) * 1000),
                "body_hint": f"{type(e).__name__}: {str(e)[:100]}"}


def main():
    calib = {}
    for path in (CALIB, CALIB_V1):
        if os.path.exists(path):
            data = json.load(open(path, encoding="utf-8"))
            calib = data.get("backends", data)   # v2 nests per-backend under "backends"
            break
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    reg = []
    for s in STATIC:
        entry = dict(s)
        probe = s["probe"]
        if probe["path"] and s["endpoint"].startswith("http"):
            base = s["endpoint"].rsplit("/v1/systemone", 1)[0]
            live = probe_http(base + probe["path"])
            entry["live"] = live
            entry["last_check"] = ts
        elif s["id"] == "c-fallback":
            ok = os.path.exists(os.path.join(HERE, "jev_fallback"))
            entry["live"] = {"status": "up" if ok else "down",
                             "detail": "binary present" if ok else "binary missing"}
            entry["last_check"] = ts
        else:
            key_set = bool(os.environ.get("CODIV_API_KEY", "").strip())
            entry["live"] = {"status": "unconfigured" if not key_set else "unknown",
                             "detail": "CODIV_API_KEY not set" if not key_set else "key set; not probed"}
            entry["last_check"] = ts
        c = calib.get(s["id"])
        entry["calibration"] = c if c else "not calibrated yet — run jevlab/analyze2.py"
        reg.append(entry)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump({"generated_at": ts, "backends": reg}, fh, indent=2)
    for e in reg:
        live = e["live"]
        print(f"{e['id']:<10} {live.get('status'):<12} {e['endpoint'][:58]}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
