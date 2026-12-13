#!/usr/bin/env python3
"""Analyse sweep results: accuracy, Brier, ECE per (backend, qtype/subtype),
overconfidence on tie items, and fit per-group temperature scaling.

Temperature fitting = the honest, feasible "training" for this box:
we do NOT touch model weights (no training code ships with laya, and a
2-CPU VM cannot RL-train a ~400M encoder). We fit the calibration layer —
one temperature T per (backend, qtype) minimizing NLL on the validation set.

Output
------
prints a report table, and writes calibration.json:
  {backend: {qtype: {"temperature": T, "ece_before":.., "ece_after":..,
                    "brier_before":.., "brier_after":.., "accuracy":.., "n":..}}}

Only stdlib (math) — no scipy needed.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
IN_PATH = os.path.join(HERE, "sweep_results.jsonl")
OUT_PATH = os.path.join(HERE, "calibration.json")


def probs_of(answer, keys):
    """Return aligned probability list for criteria keys, or None.

    Choice answers key probabilities by option label; score answers key
    them by level INDEX with a separate legend {index: label}.
    """
    if not answer:
        return None
    p = answer.get("probabilities") or {}
    legend = answer.get("legend") or {}
    # reverse legend: label -> index
    leg_rev = {}
    for idx, lab in legend.items():
        leg_rev[str(lab)] = str(idx)
        leg_rev[lab] = str(idx)
    vals = []
    for i, k in enumerate(keys):
        v = p.get(k)
        if v is None:
            v = p.get(str(k))
        if v is None:
            idx = leg_rev.get(str(k), leg_rev.get(k))
            if idx is None and not legend:
                idx = str(i)  # positional fallback
            if idx is not None:
                v = p.get(idx, p.get(str(idx)))
        if v is None:
            return None
        vals.append(float(v))
    s = sum(vals)
    if s <= 0:
        return None
    return [v / s for v in vals]


def nll_for_T(logits_list, labels, T):
    total = 0.0
    for logits, lab in zip(logits_list, labels):
        scaled = [l / T for l in logits]
        m = max(scaled)
        exps = [math.exp(x - m) for x in scaled]
        z = sum(exps)
        total += -(scaled[lab] - m - math.log(z))
    return total / len(logits_list)


def fit_temperature(logits_list, labels):
    """Golden-section search on log(T) in [log(0.05), log(20)]."""
    if not logits_list:
        return 1.0
    lo, hi = math.log(0.05), math.log(20.0)
    gr = (math.sqrt(5) - 1) / 2
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc = nll_for_T(logits_list, labels, math.exp(c))
    fd = nll_for_T(logits_list, labels, math.exp(d))
    for _ in range(60):
        if fc < fd:
            hi, fd = d, fc
            d = c
            c = hi - gr * (hi - lo)
            fc = nll_for_T(logits_list, labels, math.exp(c))
        else:
            lo, fc = c, fd
            c = d
            d = lo + gr * (hi - lo)
            fd = nll_for_T(logits_list, labels, math.exp(d))
    return math.exp((lo + hi) / 2)


def softmax(logits):
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    z = sum(exps)
    return [e / z for e in exps]


def brier(probs, label_idx):
    return sum((p - (1.0 if i == label_idx else 0.0)) ** 2
               for i, p in enumerate(probs))


def ece(pairs, bins=10):
    """pairs: (max_prob, correct_bool)."""
    if not pairs:
        return float("nan")
    tot = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [(p, c) for p, c in pairs if (p > lo and p <= hi) or (b == 0 and p == 0)]
        if not sel:
            continue
        acc = sum(1 for _, c in sel if c) / len(sel)
        conf = sum(p for p, _ in sel) / len(sel)
        tot += abs(acc - conf) * len(sel) / len(pairs)
    return tot


def _group(groups, key):
    return groups.setdefault(key, {"logits": [], "labels": [],
                                   "pairs": [], "brier": [], "err": 0})


def main():
    recs = [json.loads(l) for l in open(IN_PATH, encoding="utf-8") if l.strip()]
    groups = {}
    ties = {}
    for r in recs:
        key = (r["backend"], r["qtype"])
        if r["subtype"] == "tie":
            ties.setdefault(r["backend"], []).append(r)
            continue
        if r["error"] or not r["answer"]:
            _group(groups, key)["err"] += 1
            continue
        keys = r["criteria_keys"]
        pr = probs_of(r["answer"], keys)
        if pr is None:
            _group(groups, key)["err"] += 1
            continue
        try:
            lab = keys.index(r["label"])
        except ValueError:
            _group(groups, key)["err"] += 1
            continue
        g = _group(groups, key)
        logits = [math.log(max(p, 1e-12)) for p in pr]
        g["logits"].append(logits)
        g["labels"].append(lab)
        pred = max(range(len(pr)), key=lambda i: pr[i])
        g["pairs"].append((pr[pred], pred == lab))
        g["brier"].append(brier(pr, lab))

    calib = {}
    print(f"{'backend':<8} {'qtype':<7} {'n':>4} {'acc':>6} "
          f"{'brier':>7} {'ece':>6} {'T_fit':>7} {'brier_T':>8} {'ece_T':>6} {'err':>4}")
    for (backend, qtype) in sorted(groups):
        g = groups[(backend, qtype)]
        n = len(g["labels"])
        if n == 0:
            print(f"{backend:<8} {qtype:<7} {0:>4}  no usable answers ({g['err']} errors)")
            calib.setdefault(backend, {})[qtype] = {"n": 0, "errors": g["err"]}
            continue
        acc = sum(1 for _, c in g["pairs"] if c) / n
        br = sum(g["brier"]) / n
        e = ece(g["pairs"])
        T = fit_temperature(g["logits"], g["labels"])
        # metrics after temperature
        cal_pairs, cal_brier = [], []
        for logits, lab in zip(g["logits"], g["labels"]):
            pr = softmax([l / T for l in logits])
            pred = max(range(len(pr)), key=lambda i: pr[i])
            cal_pairs.append((pr[pred], pred == lab))
            cal_brier.append(brier(pr, lab))
        br_T = sum(cal_brier) / n
        e_T = ece(cal_pairs)
        T_hit_bound = T <= 0.0501 or T >= 19.99
        reliable = (acc >= 0.20) and not T_hit_bound
        note = ("ok" if reliable else
                ("temperature hit fitting bound: systematic bias, not miscalibration"
                 if T_hit_bound else f"accuracy {acc:.2f} below 0.20 floor"))
        print(f"{backend:<8} {qtype:<7} {n:>4} {acc:>6.3f} "
              f"{br:>7.4f} {e:>6.4f} {T:>7.3f} {br_T:>8.4f} {e_T:>6.4f} {g['err']:>4}"
              f"  reliable={reliable}")
        calib.setdefault(backend, {})[qtype] = {
            "n": n, "errors": g["err"], "accuracy": round(acc, 4),
            "brier_before": round(br, 4), "ece_before": round(e, 4),
            "temperature": round(T, 4),
            "brier_after": round(br_T, 4), "ece_after": round(e_T, 4),
            "reliable": reliable, "reliability_note": note,
        }

    print("\nTie items (correct behaviour: max-prob near 0.5, not overconfident):")
    for backend in sorted(ties):
        vals = []
        for r in ties[backend]:
            if r["error"] or not r["answer"]:
                continue
            pr = probs_of(r["answer"], r["criteria_keys"])
            if pr:
                vals.append(max(pr))
        if vals:
            print(f"  {backend}: n={len(vals)} mean_max_prob={sum(vals)/len(vals):.4f} "
                  f"max={max(vals):.4f}")
            calib.setdefault(backend, {})["tie"] = {
                "n": len(vals), "mean_max_prob": round(sum(vals) / len(vals), 4)}

    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(calib, fh, indent=2)
    print(f"\nwrote {OUT_PATH}")


if __name__ == "__main__":
    main()
