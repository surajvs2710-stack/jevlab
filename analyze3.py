#!/usr/bin/env python3
"""analyze3.py — fit calibration v3 (1,000-item set) on the CALIBRATION
split only; report honest metrics on the untouched TEST split.

Fits, per (backend, qtype):
  - temperature (golden-section NLL on calib split)
  - reliability flag (acc floor 0.20 on calib, temperature not at bound)
Fits, per qtype (on calib split, items where both backends answered):
  - stacking weight w (geometric mean: verdict^w * laya^(1-w)), grid-searched
    to minimize combined log-loss — replaces the old unjustified
    "independent agreement" boost 1-(1-c1)(1-c2)
  - conformal threshold qhat (split conformal, alpha=0.10): prediction set
    {k : p_k >= 1 - qhat} carries a >=90% coverage guarantee in expectation;
    decide only when the set is a singleton, else ABSTAIN.

Evaluates on TEST split: v1 policy (simulated) vs v2 policy (stacking +
conformal), plus permutation experiment (single vs permutation-averaged).
Writes calibration3.json. Usage: python3 analyze2.py
"""
import json
import math
import os
import zlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(HERE, "sweep_results3.jsonl")
PERM = os.path.join(HERE, "perm_results3.jsonl")
OUT = os.path.join(HERE, "calibration3.json")
ALPHA = 0.10
V1_ABSTAIN, V1_CONTEST = 0.55, 0.85


def probs_of(rec):
    """Canonical-key probability dict from a sweep record, or None."""
    ans = rec.get("answer")
    if not ans or rec.get("error"):
        return None
    p = ans.get("probabilities") or {}
    keys = rec["criteria_keys"]
    legend = ans.get("legend") or {}
    leg_rev = {str(lab): str(idx) for idx, lab in legend.items()}
    perm_of = rec.get("perm_of") or {k: k for k in keys}
    vals = {}
    for pk in keys:
        v = p.get(pk, p.get(str(pk)))
        if v is None:
            idx = leg_rev.get(str(pk))
            if idx is not None:
                v = p.get(idx, p.get(str(idx)))
        if v is None:
            return None   # incomplete distribution -> unusable, never partial
        vals[perm_of.get(pk, pk)] = float(v)
    if set(vals.keys()) != set(keys):
        return None
    s = sum(vals.values())
    if s <= 0:
        return None
    return {k: v / s for k, v in vals.items()}


def apply_T(probs, T):
    keys = list(probs.keys())
    logits = [math.log(max(probs[k], 1e-12)) / T for k in keys]
    m = max(logits)
    ex = [math.exp(x - m) for x in logits]
    z = sum(ex)
    return {k: e / z for k, e in zip(keys, ex)}


def fit_T(samples):
    """samples: list of (probs, true_key). Golden-section on log T."""
    def nll(logT):
        T = math.exp(logT)
        tot = 0.0
        for probs, y in samples:
            cp = apply_T(probs, T)
            tot -= math.log(max(cp.get(y, 1e-12), 1e-12))
        return tot / max(len(samples), 1)
    lo, hi = math.log(0.05), math.log(20.0)
    gr = (math.sqrt(5) - 1) / 2
    x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
    f1, f2 = nll(x1), nll(x2)
    for _ in range(60):
        if f1 > f2:
            lo, x1, f1, x2, f2 = x1, x2, f2, hi - gr * (hi - x1), None
            f2 = nll(x2)
        else:
            hi, x2, f2, x1, f1 = x2, x1, f1, lo + gr * (x2 - lo), None
            f1 = nll(x1)
    return math.exp((lo + hi) / 2)


def metrics(samples):
    """samples: (probs, true). Returns acc, brier, ece."""
    if not samples:
        return None
    acc = sum(1 for p, y in samples if max(p, key=p.get) == y) / len(samples)
    brier = 0.0
    bins = [[] for _ in range(10)]
    for p, y in samples:
        brier += sum((p[k] - (1.0 if k == y else 0.0)) ** 2 for k in p.keys()) / len(samples)
        top = max(p, key=p.get)
        bins[min(int(p[top] * 10), 9)].append((p[top], 1.0 if top == y else 0.0))
    ece = 0.0
    for b in bins:
        if b:
            ece += (len(b) / len(samples)) * abs(sum(c for c, _ in b) / len(b)
                                                 - sum(o for _, o in b) / len(b))
    return {"n": len(samples), "acc": round(acc, 4), "brier": round(brier, 4),
            "ece": round(ece, 4)}


def load(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    recs = [r for r in load(MAIN) if r.get("perm_index", 0) == 0]
    by = defaultdict(list)   # (backend, qtype, split) -> [(probs, label, id)]
    pair = defaultdict(dict)  # (qtype, split, id) -> {backend: probs}
    ties = defaultdict(list)
    for r in recs:
        if r["subtype"] == "tie":
            p = probs_of(r)
            if p:
                ties[r["backend"]].append(max(p.values()))
            continue
        p = probs_of(r)
        if p is None:
            continue
        by[(r["backend"], r["qtype"], r["split"])].append((p, r["label"], r["id"]))
        pair[(r["qtype"], r["split"], r["id"])][r["backend"]] = (p, r["label"])

    out = {"generation": "v3", "alpha": ALPHA, "backends": {}, "qtypes": {},
           "policy_test": {}}

    # ---- per-subtype CALIB accuracy (for the catastrophic-blindness floor:
    # a backend is unreliable for a qtype if any subtype with calib n>=25
    # scores below 0.10 there — aggregate accuracy can mask a total blind
    # spot; laya/score aggregate 0.22 hid 0/58 on counting in v3)
    sub_cal = defaultdict(lambda: [0, 0])
    for r in recs:
        if r.get("split") != "calib" or r["subtype"] == "tie":
            continue
        p = probs_of(r)
        if p is None:
            continue
        s = sub_cal[(r["backend"], r["qtype"], r["subtype"])]
        s[0] += 1 if max(p, key=p.get) == r["label"] else 0
        s[1] += 1

    # ---- per-backend temperature + reliability (fit on calib only)
    temps, reliable = {}, {}
    for be in ("verdict", "laya"):
        out["backends"][be] = {}
        for qt in ("choice", "score"):
            calib = [(p, y) for p, y, _ in by.get((be, qt, "calib"), [])]
            test = [(p, y) for p, y, _ in by.get((be, qt, "test"), [])]
            if not calib:
                continue
            T_raw = fit_T(calib)
            # Shrink toward 1.0: tiny calib sets overfit temperature (observed:
            # verdict/score ECE 0.026 raw -> 0.206 after unshrunk fit). Shrinkage
            # factor n/(n+30), then clamp to a sane band.
            shrink = len(calib) / (len(calib) + 30.0)
            T = 1.0 + (T_raw - 1.0) * shrink
            T = min(max(T, 0.4), 2.5)
            temps[(be, qt)] = T
            raw_acc = metrics(calib)["acc"]
            at_bound = T <= 0.0501 or T >= 19.99
            blind = [f"{st} {c}/{n}={c/max(n,1):.3f}"
                     for (b2, q2, st), (c, n) in sorted(sub_cal.items())
                     if b2 == be and q2 == qt and n >= 25 and (c / max(n, 1)) < 0.10]
            rel = (raw_acc >= 0.20) and not at_bound and not blind
            reliable[(be, qt)] = rel
            note = ("ok" if rel else
                    ("catastrophic subtype blind spot: " + "; ".join(blind) if blind
                     else ("temperature at bound: systematic bias" if at_bound
                           else f"calib accuracy {raw_acc:.2f} < 0.20")))
            cal_T = [(apply_T(p, T), y) for p, y in calib]
            test_T = [(apply_T(p, T), y) for p, y in test]
            out["backends"][be][qt] = {
                "temperature": round(T, 4), "reliable": rel,
                "reliability_note": note,
                "calib_raw": metrics(calib), "calib_cal": metrics(cal_T),
                "test_raw": metrics(test), "test_cal": metrics(test_T)}
            print(f"{be}/{qt}: T={T:.3f} reliable={rel} "
                  f"test acc raw={metrics(test)['acc'] if test else '-'} "
                  f"cal={metrics(test_T)['acc'] if test else '-'} "
                  f"ECE {metrics(test)['ece'] if test else '-'}->{metrics(test_T)['ece'] if test else '-'}")

    def combined(qtype, probs_by_be, w):
        """Stacked geometric-mean probs over reliable backends."""
        parts = []
        for be, p in probs_by_be.items():
            if reliable.get((be, qtype), True):
                parts.append((be, apply_T(p, temps.get((be, qtype), 1.0))))
        if not parts:
            return None
        keys = list(parts[0][1].keys())
        wsum = sum(w.get(be, 0.5) for be, _ in parts)
        if wsum < 1e-9:   # e.g. grid weight 0 on the only reliable backend
            w = {be: 1.0 for be, _ in parts}
            wsum = float(len(parts))
        comb = {}
        for k in keys:
            v = 1.0
            for be, p in parts:
                v *= max(p.get(k, 1e-12), 1e-12) ** (w.get(be, 0.5) / wsum)
            comb[k] = v
        z = sum(comb.values())
        return {k: v / z for k, v in comb.items()}

    # ---- per-qtype stacking weights + conformal threshold (calib split)
    for qt in ("choice", "score"):
        calib_pairs = {i: d for (q, s, i), d in pair.items() if q == qt and s == "calib"}
        test_pairs = {i: d for (q, s, i), d in pair.items() if q == qt and s == "test"}
        both = {i: d for i, d in calib_pairs.items() if len(d) == 2}
        best_w, best_ll = 0.5, None
        for wi in range(0, 21):
            wv = wi / 20.0
            w = {"verdict": wv, "laya": 1.0 - wv}
            ll = 0.0
            for d in both.values():
                cp = combined(qt, {b: p for b, (p, _) in d.items()}, w)
                y = next(iter(d.values()))[1]
                ll -= math.log(max(cp.get(y, 1e-12), 1e-12))
            if best_ll is None or ll < best_ll:
                best_ll, best_w = ll, wv
        weights = {"verdict": best_w, "laya": 1.0 - best_w}
        # report EFFECTIVE weights: unreliable backends carry no vote; when
        # only one backend is reliable it is the sole voter (weight 1.0),
        # whatever the (then meaningless) grid search returned.
        rel_bes = [b for b in weights if reliable.get((b, qt), True)]
        if len(rel_bes) == 1:
            weights = {b: (1.0 if b == rel_bes[0] else 0.0) for b in weights}
        elif len(rel_bes) == 2:
            eff = {b: weights[b] for b in weights}
            esum = sum(eff.values())
            weights = ({b: v / esum for b, v in eff.items()} if esum > 0
                       else {b: 0.5 for b in weights})
        # conformal threshold + alpha selection WITHOUT touching the test split:
        # fit qhat on one half of calib, verify coverage on the other half (both
        # directions, averaged). Take the most decisive alpha whose held-out
        # coverage stays within 0.03 of its target; default ALPHA if none pass.
        def _qhat(scores, alpha):
            s = sorted(scores)
            n = len(s)
            if not n:
                return 1.0
            return s[min(n, max(1, math.ceil((n + 1) * (1 - alpha)))) - 1]

        def _nc_scores(pairs):
            vals = []
            for d in pairs.values():
                cp = combined(qt, {b: p for b, (p, _) in d.items()}, weights)
                y = next(iter(d.values()))[1]
                if cp:
                    vals.append(1.0 - cp.get(y, 0.0))
            return vals

        items_c = list(calib_pairs.items())
        halfA = {i: d for i, d in items_c if zlib.crc32(i.encode()) % 2 == 0}
        halfB = {i: d for i, d in items_c if zlib.crc32(i.encode()) % 2 == 1}
        diag_alpha = ALPHA
        for alpha in (0.05, 0.10, 0.15, 0.20, 0.25):
            covs = []
            for fit_h, eval_h in ((halfA, halfB), (halfB, halfA)):
                qh = _qhat(_nc_scores(fit_h), alpha)
                es = _nc_scores(eval_h)
                if es:
                    covs.append(sum(1 for s in es if s <= qh) / len(es))
            if covs and (sum(covs) / len(covs)) >= (1 - alpha) - 0.03:
                diag_alpha = alpha  # ascending scan keeps the most decisive passer
        # Operational alpha stays at the principled ALPHA: split-half estimates
        # on ~37 items/half proved optimistic against the held-out test split
        # (observed coverage 64% vs 75% target at alpha=0.25). diag_alpha is
        # recorded for transparency only, never auto-applied.
        chosen_alpha = ALPHA
        qhat = _qhat(_nc_scores(calib_pairs), chosen_alpha)
        n = len(_nc_scores(calib_pairs))

        # ---- certified floor (fitted on CALIB only): conformal singletons
        # whose top combined probability is low were right only ~46% of the
        # time on v3 test — a singleton set is necessary but not sufficient.
        # Scan top-prob floors on the calib split; take the smallest floor
        # whose calib certified accuracy >= 0.80 (else the largest scanned).
        def _cert_scan(pairs, qh):
            rows = {tau: [0, 0] for tau in (0.34, 0.40, 0.45, 0.50, 0.55, 0.60)}
            for d in pairs.values():
                cp = combined(qt, {b: p for b, (p, _) in d.items()}, weights)
                y = next(iter(d.values()))[1]
                if cp is None:
                    continue
                pset = [k for k, v in cp.items() if v >= 1.0 - qh]
                if len(pset) != 1:
                    continue
                top = pset[0]
                for tau in rows:
                    if cp[top] >= tau:
                        rows[tau][1] += 1
                        rows[tau][0] += 1 if top == y else 0
            return rows
        scan = _cert_scan(calib_pairs, qhat)
        floor = 0.60
        for tau in (0.34, 0.40, 0.45, 0.50, 0.55, 0.60):
            c, m = scan[tau]
            if m >= 10 and (c / m) >= 0.80:
                floor = tau
                break
        out["qtypes"][qt] = {"weights": {k: round(v, 3) for k, v in weights.items()},
                             "alpha": chosen_alpha,
                             "alpha_diagnostic_splithalf": diag_alpha,
                             "conformal_qhat": round(qhat, 4), "n_calib_conformal": n,
                             "decide_min_prob": floor,
                             "cert_scan_calib": {str(t): {"correct": c, "n": m}
                                                 for t, (c, m) in scan.items()}}
        print(f"{qt}: stacking weights={weights} alpha={chosen_alpha} "
              f"(diagnostic {diag_alpha}) conformal qhat={qhat:.4f} (n={n}) "
              f"certified floor={floor} scan={ {t: scan[t] for t in scan} }")

        # ---- policy comparison on TEST split
        def v1(d):
            live = []
            for be, (p, _) in d.items():
                if not reliable.get((be, qt), True):
                    continue
                cp = apply_T(p, temps.get((be, qt), 1.0))
                top = max(cp, key=cp.get)
                live.append((be, top, cp[top]))
            if len(live) == 2:
                (_, p1, c1), (_, p2, c2) = live
                if p1 == p2:
                    comb = 1.0 - (1.0 - c1) * (1.0 - c2)
                    return (p1, comb) if comb >= V1_ABSTAIN else (None, comb)
                if max(c1, c2) >= V1_CONTEST:
                    return (p1 if c1 >= c2 else p2), max(c1, c2)
                return None, max(c1, c2)
            if len(live) == 1:
                return (live[0][1], live[0][2]) if live[0][2] >= V1_ABSTAIN else (None, live[0][2])
            return None, 0.0

        def v2(d):
            cp = combined(qt, {b: p for b, (p, _) in d.items()}, weights)
            if cp is None:
                return None, None, 0
            thr = 1.0 - out["qtypes"][qt]["conformal_qhat"]
            pset = [k for k, v in cp.items() if v >= thr]
            if (len(pset) == 1
                    and cp[pset[0]] >= out["qtypes"][qt].get("decide_min_prob", 0.0)):
                return pset[0], cp, len(pset)
            return None, cp, len(pset)

        stats = {"v1": [0, 0, 0], "v2": [0, 0, 0], "cov": 0, "sets": 0.0}
        for d in test_pairs.values():
            y = next(iter(d.values()))[1]
            dec, _ = v1(d)
            stats["v1"][0] += 1
            if dec is not None:
                stats["v1"][1] += 1
                stats["v1"][2] += 1 if dec == y else 0
            dec2, cp2, sz = v2(d)
            stats["v2"][0] += 1
            if dec2 is not None:
                stats["v2"][1] += 1
                stats["v2"][2] += 1 if dec2 == y else 0
            if cp2 is not None:
                stats["cov"] += 1 if y in [k for k, v in cp2.items()
                                           if v >= 1.0 - out["qtypes"][qt]["conformal_qhat"]] else 0
                stats["sets"] += sz
        n = max(stats["v1"][0], 1)
        out["policy_test"][qt] = {
            "n_test": stats["v1"][0],
            "v1": {"decided": stats["v1"][1],
                   "selective_acc": round(stats["v1"][2] / max(stats["v1"][1], 1), 4)},
            "v2": {"decided": stats["v2"][1],
                   "selective_acc": round(stats["v2"][2] / max(stats["v2"][1], 1), 4),
                   "coverage": round(stats["cov"] / n, 4),
                   "mean_set_size": round(stats["sets"] / n, 3)}}
        print(f"{qt} TEST: v1 decided {stats['v1'][1]}/{n} sel-acc "
              f"{stats['v1'][2]}/{max(stats['v1'][1],1)} | v2 decided {stats['v2'][1]}/{n} "
              f"sel-acc {stats['v2'][2]}/{max(stats['v2'][1],1)} coverage "
              f"{stats['cov']}/{n} mean-set {stats['sets']/n:.2f}")

    # ---- per-subtype held-out accuracy (argmax is temperature-invariant,
    # so this is the raw model ranking quality per task family)
    sub = defaultdict(lambda: [0, 0])
    for r in recs:
        if r.get("split") != "test" or r["subtype"] == "tie":
            continue
        p = probs_of(r)
        if p is None:
            continue
        s = sub[(r["backend"], r["subtype"])]
        s[0] += 1 if max(p, key=p.get) == r["label"] else 0
        s[1] += 1
    out["subtype_test_acc"] = {
        f"{b}/{s}": {"correct": v[0], "n": v[1],
                     "acc": round(v[0] / max(v[1], 1), 4)}
        for (b, s), v in sorted(sub.items())}
    print("\nper-subtype TEST accuracy:")
    for (b, s), v in sorted(sub.items()):
        print(f"  {b:<8} {s:<12} {v[0]}/{v[1]} = {v[0] / max(v[1], 1):.3f}")

    out["ties_maxprob"] = {be: {"n": len(v),
                                "mean_max": round(sum(v) / len(v), 4) if v else None}
                           for be, v in ties.items()}

    # ---- permutation experiment
    perm = load(PERM)
    if perm:
        per = defaultdict(dict)  # (id, backend) -> {perm_index: probs}
        for r in perm:
            p = probs_of(r)
            if p:
                per[(r["id"], r["backend"])][r.get("perm_index", 0)] = (p, r["orig_label"])
        flip = defaultdict(lambda: [0, 0])
        accs = defaultdict(lambda: {"single": [0, 0], "avg": [0, 0]})
        for (iid, be), d in per.items():
            if 0 not in d:
                continue
            p0, y = d[0]
            a0 = max(p0, key=p0.get)
            keys = list(p0.keys())
            mean = {k: sum(dd[0].get(k, 0.0) for dd in d.values()) / len(d) for k in keys}
            z = sum(mean.values())
            mean = {k: v / z for k, v in mean.items()}
            am = max(mean, key=mean.get)
            flip[be][1] += 1
            if any(max(dd[0], key=dd[0].get) != a0 for dd in d.values()):
                flip[be][0] += 1
            accs[be]["single"][0] += 1 if a0 == y else 0
            accs[be]["single"][1] += 1
            accs[be]["avg"][0] += 1 if am == y else 0
            accs[be]["avg"][1] += 1
        out["permutation"] = {
            be: {"items": accs[be]["single"][1],
                 "flip_rate": round(flip[be][0] / max(flip[be][1], 1), 4),
                 "acc_single": round(accs[be]["single"][0] / max(accs[be]["single"][1], 1), 4),
                 "acc_perm_avg": round(accs[be]["avg"][0] / max(accs[be]["avg"][1], 1), 4)}
            for be in accs}
        for be, s in out["permutation"].items():
            print(f"perm {be}: flip-rate {s['flip_rate']} acc single {s['acc_single']} "
                  f"-> perm-avg {s['acc_perm_avg']} (n={s['items']})")

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
