#!/usr/bin/env python3
"""sweep2.py — dual-backend sweep for validation set v2 (+ permutation mode).

Main mode: every item x both backends, raw answers appended verbatim.
Perm mode (--perms K): each CHOICE item is additionally asked under K
deterministic key-relabeled permutations (identity + K-1 shuffles), so
option-order sensitivity and permutation-averaged accuracy can be measured.
Records carry perm_index (0 = original order) and perm_of {perm_key: orig_key}
so probabilities can always be mapped back to canonical keys.

Resumable: existing (id, backend, perm_index) records are skipped.
"""
import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))

BACKENDS = [
    {"name": "verdict", "url": "http://127.0.0.1:8080/v1/systemone",
     "model": "verdict-1.4", "key": os.environ.get("JEVLAB_VERDICT_KEY", "local"), "timeout": 45.0},
    {"name": "typed", "url": "http://127.0.0.1:8092/v1/systemone",
     "model": "typed-decisions", "key": os.environ.get("JEVLAB_LAYA_KEY", "local"), "timeout": 90.0},
]


def ask(be, item, criteria):
    question = {"type": item["qtype"], "instructions": item["instructions"],
                "criteria": criteria}
    body = json.dumps({
        "state": f"validation item {item['id']} ({item['subtype']})",
        "model": be["model"],
        "questions": {"q": question},
    }).encode()
    req = urllib.request.Request(
        be["url"], data=body,
        headers={"Authorization": f"Bearer {be['key']}",
                 "Content-Type": "application/json", "Accept": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=be["timeout"]) as resp:
            raw = json.loads(resp.read().decode())
        return raw.get("answers", {}).get("q"), int((time.monotonic() - t0) * 1000), None
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode()[:200]
        except Exception:
            detail = ""
        return None, int((time.monotonic() - t0) * 1000), f"http_{exc.code} {detail}"
    except Exception as exc:
        return None, int((time.monotonic() - t0) * 1000), f"{type(exc).__name__}: {str(exc)[:200]}"


def permutations(item, k):
    """Yield (perm_index, permuted_criteria, permuted_label, perm_of).
    perm_of maps permuted key -> original key."""
    keys = list(item["criteria"].keys())
    prng = random.Random(zlib.crc32(item["id"].encode()) + 777)
    seen = [tuple(keys)]
    yield 0, dict(item["criteria"]), item["label"], {k2: k2 for k2 in keys}
    idx = 1
    guard = 0
    while idx < k and guard < 50:
        guard += 1
        order = keys[:]
        prng.shuffle(order)
        if tuple(order) in seen:
            continue
        seen.append(tuple(order))
        newcrit = {keys[j]: item["criteria"][order[j]] for j in range(len(keys))}
        perm_of = {keys[j]: order[j] for j in range(len(keys))}
        newlabel = item["label"]
        if item["label"] in perm_of.values():
            newlabel = [pk for pk, ok in perm_of.items() if ok == item["label"]][0]
        yield idx, newcrit, newlabel, perm_of
        idx += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=os.path.join(HERE, "validation_set2.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "sweep_results2.jsonl"))
    ap.add_argument("--perms", type=int, default=1,
                    help="permutations per choice item (1 = plain sweep)")
    ap.add_argument("--only-subtype", default=None)
    ap.add_argument("--only-backend", choices=["verdict", "laya", "typed"], default=None)
    args = ap.parse_args()

    backends = [b for b in BACKENDS
                if not args.only_backend or b["name"] == args.only_backend]

    items = [json.loads(l) for l in open(args.set, encoding="utf-8") if l.strip()]
    if args.only_subtype:
        items = [it for it in items if it["subtype"] == args.only_subtype]

    done = set()
    if os.path.exists(args.out):
        for l in open(args.out, encoding="utf-8"):
            try:
                d = json.loads(l)
                done.add((d["id"], d["backend"], d.get("perm_index", 0)))
            except Exception:
                pass

    n_new = 0
    with open(args.out, "a", encoding="utf-8") as fh:
        for item in items:
            if item["qtype"] == "choice" and args.perms > 1:
                variants = list(permutations(item, args.perms))
            else:
                variants = [(0, item["criteria"], item["label"],
                             {k: k for k in (item["criteria"].keys()
                                              if isinstance(item["criteria"], dict)
                                              else item["criteria"])})]
            for pidx, crit, plabel, perm_of in variants:
                for be in backends:
                    if (item["id"], be["name"], pidx) in done:
                        continue
                    ans, latency, err = ask(be, item, crit)
                    rec = {"id": item["id"], "backend": be["name"],
                           "qtype": item["qtype"], "subtype": item["subtype"],
                           "split": item.get("split"), "label": plabel,
                           "orig_label": item["label"], "perm_index": pidx,
                           "perm_of": perm_of,
                           "criteria_keys": (list(crit.keys()) if isinstance(crit, dict)
                                             else list(crit)),
                           "answer": ans, "latency_ms": latency, "error": err}
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    n_new += 1
                    print(f"[{n_new}] {item['id']} p{pidx} {be['name']}: "
                          f"{'ERR ' + str(err)[:60] if err else f'ok {latency}ms'}", flush=True)
    print(f"done, {n_new} new records -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
