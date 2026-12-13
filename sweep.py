#!/usr/bin/env python3
"""Sweep the labelled validation set across both local decision backends.

For every item in validation_set.jsonl, POST one question to each backend
(verdict @8080, laya @8090) and append the RAW answer to sweep_results.jsonl.

Each output line: {id, backend, qtype, subtype, label, criteria_keys,
                   answer: <raw answer dict or null>, latency_ms, error}

Raw answers are kept verbatim — calibration/analysis scripts parse them.
Idempotent-ish: use --fresh to wipe previous results, else appends.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SET_PATH = os.path.join(HERE, "validation_set.jsonl")
OUT_PATH = os.path.join(HERE, "sweep_results.jsonl")

BACKENDS = [
    {"name": "verdict", "url": "http://127.0.0.1:8080/v1/systemone",
     "model": "verdict-1.4", "key": os.environ.get("JEVLAB_VERDICT_KEY", "local"), "timeout": 45.0},
    {"name": "laya", "url": "http://127.0.0.1:8090/v1/systemone",
     "model": "laya-en", "key": os.environ.get("JEVLAB_LAYA_KEY", "local"), "timeout": 90.0},
]


def ask(be, item):
    qname = "q"
    question = {"type": item["qtype"], "instructions": item["instructions"],
                "criteria": item["criteria"]}
    body = json.dumps({
        "state": f"validation item {item['id']} ({item['subtype']})",
        "model": be["model"],
        "questions": {qname: question},
    }).encode()
    req = urllib.request.Request(
        be["url"], data=body,
        headers={"Authorization": f"Bearer {be['key']}",
                 "Content-Type": "application/json",
                 "Accept": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=be["timeout"]) as resp:
            raw = json.loads(resp.read().decode())
        latency = int((time.monotonic() - t0) * 1000)
        ans = raw.get("answers", {}).get(qname)
        return ans, latency, None
    except urllib.error.HTTPError as exc:
        latency = int((time.monotonic() - t0) * 1000)
        try:
            detail = exc.read().decode()[:200]
        except Exception:
            detail = ""
        return None, latency, f"http_{exc.code} {detail}"
    except Exception as exc:
        latency = int((time.monotonic() - t0) * 1000)
        return None, latency, f"{type(exc).__name__}: {str(exc)[:200]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--only", choices=["verdict", "laya"], default=None)
    args = ap.parse_args()

    items = [json.loads(l) for l in open(SET_PATH, encoding="utf-8") if l.strip()]
    if args.fresh and os.path.exists(OUT_PATH):
        os.remove(OUT_PATH)
    done = set()
    if os.path.exists(OUT_PATH):
        for l in open(OUT_PATH, encoding="utf-8"):
            try:
                d = json.loads(l)
                done.add((d["id"], d["backend"]))
            except Exception:
                pass

    backends = [b for b in BACKENDS if not args.only or b["name"] == args.only]
    n_new = 0
    with open(OUT_PATH, "a", encoding="utf-8") as fh:
        for item in items:
            for be in backends:
                if (item["id"], be["name"]) in done:
                    continue
                ans, latency, err = ask(be, item)
                rec = {"id": item["id"], "backend": be["name"],
                       "qtype": item["qtype"], "subtype": item["subtype"],
                       "label": item["label"],
                       "criteria_keys": (list(item["criteria"].keys())
                                         if isinstance(item["criteria"], dict)
                                         else list(item["criteria"])),
                       "answer": ans, "latency_ms": latency, "error": err}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                n_new += 1
                status = "ERR" if err else f"ok {latency}ms"
                print(f"[{n_new}] {item['id']} {be['name']}: {status}", flush=True)
    print(f"done, {n_new} new records -> {OUT_PATH}")


if __name__ == "__main__":
    sys.exit(main())
