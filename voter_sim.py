#!/usr/bin/env python3
"""voter_sim.py - compare voter configurations on validation_set3, offline.

For each config (set of backends): per-backend temperature fitted on CALIB
only (analyze3 shrinkage rule), stacking weights by calib log-loss over a
weight grid, split-conformal qhat on CALIB combined probs (alpha=0.10),
certified floor 0.60. Report on TEST: coverage, certified n, certified
accuracy (with the usual small-n caution). Baseline verdict+laya must
reproduce the shipped v3 numbers (sanity anchor).
"""
import itertools
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze3  # noqa: E402  (probs_of, fit_T)

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {
    "verdict": os.path.join(HERE, "sweep_results3_onnx.jsonl"),   # live engine
    "laya": os.path.join(HERE, "sweep_results3.jsonl"),           # laya rows only
    "typed": os.path.join(HERE, "sweep_results3_typed.jsonl"),
    "deberta": os.path.join(HERE, "sweep_results3_deberta.jsonl"),
}
ALPHA = 0.10
FLOOR = 0.60


def load_backend(name):
    recs = {}
    path = FILES[name]
    if not os.path.exists(path):
        return recs
    for line in open(path):
        r = json.loads(line)
        if r.get("backend") != name or r.get("perm_index", 0) != 0:
            continue
        p = analyze3.probs_of(r)
        if p is None:
            continue
        recs[r["id"]] = {"probs": p, "label": r["label"], "qtype": r["qtype"],
                         "split": r["split"], "subtype": r["subtype"]}
    return recs


def cal_T(probs, T):
    keys = list(probs.keys())
    logits = [math.log(max(float(probs[k]), 1e-12)) / T for k in keys]
    m = max(logits)
    ex = [math.exp(x - m) for x in logits]
    z = sum(ex)
    return {k: e / z for k, e in zip(keys, ex)}


def qhat_of(scores):
    n = len(scores)
    rank = math.ceil((n + 1) * (1 - ALPHA))
    s = sorted(scores)
    return s[min(rank, n) - 1] if n else 1.0


def combine(prob_list, weights):
    keys = list(prob_list[0].keys())
    out = {}
    wsum = sum(weights) or 1.0
    for k in keys:
        v = 1.0
        for p, w in zip(prob_list, weights):
            v *= max(p.get(k, 1e-12), 1e-12) ** (w / wsum)
        out[k] = v
    z = sum(out.values())
    return {k: v / z for k, v in out.items()}


def eval_config(names, data, qtype):
    ids = None
    for nm in names:
        s = {i for i, r in data[nm].items() if r["qtype"] == qtype}
        ids = s if ids is None else ids & s
    ids = sorted(ids or [])
    calib = [i for i in ids if data[names[0]][i]["split"] == "calib"]
    test = [i for i in ids if data[names[0]][i]["split"] == "test"]

    temps = {}
    for nm in names:
        pairs = [(data[nm][i]["probs"], data[nm][i]["label"]) for i in calib]
        T_raw = analyze3.fit_T(pairs)
        shrink = len(pairs) / (len(pairs) + 30.0)
        T = 1.0 + (T_raw - 1.0) * shrink
        temps[nm] = min(max(T, 0.4), 2.5)

    def cp(nm, i):
        return cal_T(data[nm][i]["probs"], temps[nm])

    if len(names) == 2:
        grid = [(w, 1 - w) for w in [x / 20 for x in range(21)]]
    elif len(names) == 1:
        grid = [(1.0,)]
    else:
        base = [0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0]
        grid = [c for c in itertools.product(base, repeat=len(names))
                if 0.9 <= sum(c) <= 1.1]
    best, best_ll = None, float("inf")
    for w in grid:
        ll = 0.0
        for i in calib:
            comb = combine([cp(nm, i) for nm in names], list(w))
            ll -= math.log(max(comb[data[names[0]][i]["label"]], 1e-12))
        if ll < best_ll:
            best_ll, best = ll, w
    wsum = sum(best) or 1.0
    weights = {nm: round(w / wsum, 3) for nm, w in zip(names, best)}

    scores = []
    for i in calib:
        comb = combine([cp(nm, i) for nm in names], list(best))
        y = data[names[0]][i]["label"]
        scores.append(1.0 - comb[y])
    qh = qhat_of(scores)

    cov = cert = cert_ok = 0
    for i in test:
        comb = combine([cp(nm, i) for nm in names], list(best))
        y = data[names[0]][i]["label"]
        pset = [k for k, v in comb.items() if v >= 1.0 - qh]
        if y in pset:
            cov += 1
        if len(pset) == 1 and comb[pset[0]] >= FLOOR:
            cert += 1
            cert_ok += 1 if pset[0] == y else 0
    n = len(test)
    return {"n_test": n, "coverage": round(cov / n, 4) if n else None,
            "certified": cert,
            "certified_acc": round(cert_ok / cert, 4) if cert else None,
            "certified_correct": cert_ok, "qhat": round(qh, 4),
            "weights": weights,
            "temps": {k: round(v, 4) for k, v in temps.items()}}


def main():
    data = {nm: load_backend(nm) for nm in FILES}
    for nm, d in data.items():
        for qt in ("choice", "score"):
            rows = [r for r in d.values() if r["qtype"] == qt]
            for split in ("calib", "test"):
                s = [r for r in rows if r["split"] == split]
                if s:
                    acc = sum(1 for r in s
                              if max(r["probs"], key=r["probs"].get) == r["label"]) / len(s)
                    print(f"RAW {nm}/{qt}/{split}: acc {acc:.4f} (n={len(s)})")
    print()
    configs = [("verdict", "laya"), ("verdict", "typed"), ("verdict", "deberta"),
               ("verdict", "laya", "typed"), ("verdict", "laya", "deberta"),
               ("verdict", "typed", "deberta"),
               ("verdict", "laya", "typed", "deberta"), ("typed",), ("deberta",)]
    for cfg in configs:
        if any(not data[nm] for nm in cfg):
            continue
        for qt in ("choice", "score"):
            try:
                r = eval_config(list(cfg), data, qt)
            except Exception as exc:
                print(f"{'+'.join(cfg)}/{qt}: ERROR {exc}")
                continue
            print(f"{'+'.join(cfg)}/{qt}: n={r['n_test']} coverage={r['coverage']} "
                  f"certified={r['certified']} ({r['certified_correct']} correct, "
                  f"acc={r['certified_acc']}) qhat={r['qhat']} weights={r['weights']} "
                  f"temps={r['temps']}")


if __name__ == "__main__":
    main()
