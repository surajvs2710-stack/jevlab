#!/usr/bin/env python3
"""consensus.py — the local JEV consensus policy layer.

Real consensus (not failover): every structured decision is put to BOTH
local decision models — Verdict (8080) and Laya (8090) — independently.
Their per-option probabilities are calibrated with locally-fitted
temperatures (jevlab/calibration.json), then combined:

  agree      -> decision, confidence boosted by independent agreement
  disagree   -> contested: decided only if one side is strongly confident,
                else ABSTAIN (better to say "I don't know" than to guess)
  low conf   -> ABSTAIN below ABSTAIN_BELOW
  one down   -> single-model decision, flagged
  both down  -> compiled C fallback engine (labelled c-fallback, never a model)

Policy v3 (calibration3.json preferred, else calibration2.json — fitted on
a calibration split, reported on a held-out test split): deterministic
solvers answer exactly-decidable shapes first (provenance solver:<name>);
everything else is permutation-averaged, temperature-calibrated, combined
with learned stacking weights, and gated by a split-conformal prediction
set plus a certified probability floor — decide only on a singleton set
above the floor, else ABSTAIN. Policy v1 (below) remains as the fallback
when no v2/v3 calibration exists.

Free-text consults frame the task as proceed / verify-first / stop-and-ask
and run the same structured consensus (this module has no dependency on any agent harness).

Nothing here claims a model is answering when it is not. The `backend`
field always names what actually decided.
"""
import json
import math
import os
import random
import subprocess
import threading
import time
import urllib.error
import urllib.request
import zlib
import importlib.util as _ilu
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
CALIB_PATH = os.path.join(HERE, "calibration.json")
CALIB2_PATH = os.path.join(HERE, "calibration2.json")
CALIB3_PATH = os.path.join(HERE, "calibration3.json")
FALLBACK_BIN = os.path.join(HERE, "jev_fallback")
DECISIONS_DIR = os.path.join(HERE, "decisions")
LOG_PATH = os.environ.get("JEVLAB_LOG", os.path.join(HERE, "jev_decisions.log"))

BACKENDS = [
    {"id": "verdict", "url": "http://127.0.0.1:8080/v1/systemone",
     "model": "verdict-1.4", "key": os.environ.get("JEVLAB_VERDICT_KEY", "local"), "timeout": 40.0},
    {"id": "laya", "url": "http://127.0.0.1:8090/v1/systemone",
     "model": "laya-en", "key": os.environ.get("JEVLAB_LAYA_KEY", "local"), "timeout": 75.0},
]

# Provisional policy thresholds — set from jevlab validation metrics (n=200,
# 2026-09-30). Re-tune when the validation set grows.
ABSTAIN_BELOW = 0.55   # calibrated max-prob below this -> abstain
CONTEST_WIN = 0.85     # disagreement resolved only by strong conviction.
                       # 0.85 (not 0.75): laya hits ~0.80 max-prob on TRUE TIES
                       # (validation), so 0.75 would let an overconfident
                       # tie-vote win a contest. Documented limitation:
                       # laya is overconfident on ties; verdict is not (0.58).


def _load_calibration():
    try:
        with open(CALIB_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def _reliable(backend_id, qtype):
    """A (backend, qtype) vote counts only if validation showed it reliable.
    Unreliable votes are still recorded, but excluded from the decision."""
    cal = _load_calibration()
    try:
        info = cal[backend_id][qtype]
        return bool(info.get("reliable", True)), info.get("reliability_note", "")
    except Exception:
        return True, "no calibration data"


def _temperature(backend_id, qtype):
    cal = _load_calibration()
    try:
        return float(cal[backend_id][qtype]["temperature"])
    except Exception:
        return 1.0


def calibrate(probs, backend_id, qtype):
    """Apply fitted temperature to a prob dict; renormalize. Order-preserving."""
    keys = list(probs.keys())
    vals = [max(float(probs[k]), 1e-12) for k in keys]
    T = _temperature(backend_id, qtype)
    logits = [math.log(v) / T for v in vals]
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    z = sum(exps)
    return {k: e / z for k, e in zip(keys, exps)}


def ask_one(be, question, state, timeout=None):
    """POST one question to one backend. Returns (answer|None, latency_ms, error)."""
    body = json.dumps({
        "state": state, "model": be["model"],
        "questions": {"q": question},
    }).encode()
    req = urllib.request.Request(
        be["url"], data=body,
        headers={"Authorization": f"Bearer {be['key']}",
                 "Content-Type": "application/json", "Accept": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout or be["timeout"]) as resp:
            raw = json.loads(resp.read().decode())
        latency = int((time.monotonic() - t0) * 1000)
        return raw.get("answers", {}).get("q"), latency, None
    except urllib.error.HTTPError as exc:
        latency = int((time.monotonic() - t0) * 1000)
        return None, latency, f"http_{exc.code}"
    except Exception as exc:
        latency = int((time.monotonic() - t0) * 1000)
        return None, latency, f"{type(exc).__name__}: {str(exc)[:120]}"


def ask_batch(be, questions, state, timeout=None):
    """POST several named questions in ONE request; returns
    ({name: answer}, latency_ms, error). Both local servers batch encoder
    forward passes, so N permutations in one request cost little more than
    one call (measured 2026-10-04: verdict 3-in-1 = 0.72s vs 3x0.40s)."""
    body = json.dumps({
        "state": state, "model": be["model"], "questions": questions,
    }).encode()
    req = urllib.request.Request(
        be["url"], data=body,
        headers={"Authorization": f"Bearer {be['key']}",
                 "Content-Type": "application/json", "Accept": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout or be["timeout"]) as resp:
            raw = json.loads(resp.read().decode())
        latency = int((time.monotonic() - t0) * 1000)
        return raw.get("answers", {}) or {}, latency, None
    except urllib.error.HTTPError as exc:
        latency = int((time.monotonic() - t0) * 1000)
        return {}, latency, f"http_{exc.code}"
    except Exception as exc:
        latency = int((time.monotonic() - t0) * 1000)
        return {}, latency, f"{type(exc).__name__}: {str(exc)[:120]}"


def _probs_of(answer, keys):
    """Align probabilities to criteria keys. Choice answers key by label;
    score answers key by level index with a legend {index: label}."""
    if not answer:
        return None
    p = answer.get("probabilities") or {}
    legend = answer.get("legend") or {}
    leg_rev = {}
    for idx, lab in legend.items():
        leg_rev[str(lab)] = str(idx)
    vals = []
    for i, k in enumerate(keys):
        v = p.get(k, p.get(str(k)))
        if v is None:
            idx = leg_rev.get(str(k))
            if idx is None and not legend:
                idx = str(i)
            if idx is not None:
                v = p.get(idx, p.get(str(idx)))
        if v is None:
            return None
        vals.append(float(v))
    s = sum(vals)
    if s <= 0:
        return None
    return {k: v / s for k, v in zip(keys, vals)}


def c_fallback(task, options, mode="choice"):
    """Compiled C heuristic. Labelled, fixed 0.5 confidence, never a model."""
    payload = json.dumps({"task": task, "options": options, "mode": mode})
    try:
        out = subprocess.run([FALLBACK_BIN], input=payload.encode(),
                             capture_output=True, timeout=10)
        return json.loads(out.stdout.decode())
    except Exception as exc:
        return {"backend": "c-fallback",
                "error": f"fallback binary failed: {type(exc).__name__}"}


# ------------------------------------------------- deterministic solvers
# Validated 2026-10-04 by the 50-agent pipeline: 620/620 across arithmetic,
# ranking, constraint, tie, achievement, manday and slab on validation_set3,
# independently recomputed three times. Exact computation, abstains (None)
# by construction on ties, ambiguity and unparsable input. Anything a solver
# cannot parse falls through to the model path unchanged.
def _load_solver_mod(name, fname):
    try:
        spec = _ilu.spec_from_file_location(name, os.path.join(HERE, "solvers", fname))
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:
        return None


_SOLVER_MODS = {
    "constraint": _load_solver_mod("jev_constraint_solver", "constraint_solver.py"),
    "arithmetic_ranking": _load_solver_mod("jev_arithrank_solver",
                                           "arithmetic_ranking_solver.py"),
    "ratio": _load_solver_mod("jev_ratio_solver", "ratio_solver.py"),
}

_RANK_WORDS = ("highest", "lowest", "largest", "smallest", "biggest",
               "maximum", "minimum", "greatest")
_ARITH_WORDS = ("expression", "value", "equals", "which of") + _RANK_WORDS

_BARE_NUM_RE = None  # built lazily (re import kept local to this block)


def _is_expression(text):
    """True only for pure arithmetic strings like '8 * 9' or '9+41' (digits,
    operators, spaces) — never for labeled values like 'Beat of Pooja: sales
    Rs 6.84 lakh'. Ranking must not read the leading operand of an
    expression as a value (caught live 2026-10-04 on the arithmetic tie)."""
    import re
    global _BARE_NUM_RE
    if _BARE_NUM_RE is None:
        _BARE_NUM_RE = (
            re.compile(r"^[\d\s\.\+\-\*/xX%()]+$"),
            re.compile(r"[\+\-\*/xX%]"))
    chars_re, op_re = _BARE_NUM_RE
    s = str(text or "")
    return bool(chars_re.match(s)) and bool(op_re.search(s))


def _try_solvers(instructions, criteria):
    """Deterministic first pass. Returns (winner_key, provenance) or None.

    Priority: constraint (explicit rules) > arithmetic (expressions) >
    achievement/manday/slab (ratio shapes) > ranking (numbers, only when the
    instruction asks for an extreme). None means 'not computationally
    decidable' — the models then judge it, never a guess.
    """
    if not isinstance(criteria, dict) or len(criteria) < 2:
        return None
    instr_l = str(instructions or "").lower()
    item = {"instructions": instructions, "criteria": criteria}

    m = _SOLVER_MODS.get("constraint")
    if m is not None:
        win = m.solve(instructions, criteria)
        if win in criteria:
            return win, "solver:constraint"

    m = _SOLVER_MODS.get("arithmetic_ranking")
    if (m is not None and any(w in instr_l for w in _ARITH_WORDS)
            and all(m.eval_arithmetic(v) is not None for v in criteria.values())):
        win = m.solve_arithmetic(instructions, criteria)
        if win in criteria:
            return win, "solver:arithmetic"

    m = _SOLVER_MODS.get("ratio")
    if m is not None:
        for name, fn in (("achievement", m.solve_achievement),
                         ("manday", m.solve_manday),
                         ("slab", m.solve_slab)):
            win = fn(item)
            if win in criteria:
                return win, "solver:" + name

    m = _SOLVER_MODS.get("arithmetic_ranking")
    if (m is not None and any(w in instr_l for w in _RANK_WORDS)
            and all(not _is_expression(v) for v in criteria.values())
            and all(m.parse_value(v) is not None for v in criteria.values())):
        win = m.solve_ranking(instructions, criteria)
        if win in criteria:
            return win, "solver:ranking"
    return None


def decide_structured(instructions, criteria, qtype="choice", state=""):
    """Put one structured question to both models; return the consensus.

    Policy v2 (calibration2.json present): permutation-averaged calibrated
    probabilities, learned stacking weights, split-conformal abstention.
    Falls back to the v1 policy below when v2 calibration is missing.

    Deterministic solvers run first (choice only): shapes that compute
    exactly (arithmetic, ranking, constraint, achievement, manday, slab)
    are answered by exact code with provenance solver:<name>; everything
    else falls through to the models.
    """
    if qtype == "choice":
        solved = _try_solvers(instructions, criteria)
        if solved is not None:
            key, provenance = solved
            result = {"qtype": "choice", "policy": "solver-first+v3",
                      "backend": provenance, "models": {},
                      "abstained": False, "excluded_votes": [],
                      "confidence": 1.0,
                      "combined_probabilities":
                          {k: 1.0 if k == key else 0.0 for k in criteria},
                      "prediction_set": [key], "agreement": None,
                      "decision": key, "status": "decided",
                      "perms": 0, "fast_lane": False, "solver": provenance,
                      "reason": "deterministic solver answered exactly "
                                "(validated 620/620 on the local validation "
                                "set; correct by construction for this shape, "
                                "no model vote used)"}
            _archive(result, instructions)
            return result
    v2 = _load_v2()
    if v2 and qtype in v2.get("qtypes", {}):
        return _decide_v2(instructions, criteria, qtype, state, v2)
    return _decide_v1(instructions, criteria, qtype, state)


# ----------------------------------------------------------------- policy v2
PERMS_V2 = 3   # option-order permutations averaged per model (choice only)


def _load_v2():
    """Prefer the newest calibration generation (v3 > v2)."""
    for path in (CALIB3_PATH, CALIB2_PATH):
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            continue
    return None


def _cal_T(probs, T):
    keys = list(probs.keys())
    logits = [math.log(max(float(probs[k]), 1e-12)) / T for k in keys]
    m = max(logits)
    ex = [math.exp(x - m) for x in logits]
    z = sum(ex)
    return {k: e / z for k, e in zip(keys, ex)}


def _perm_variants(criteria, seed_text):
    """Deterministic key-relabeled permutations (identity first).
    Yields (permuted_criteria, perm_of) with perm_of: perm_key -> orig_key."""
    keys = list(criteria.keys())
    prng = random.Random(zlib.crc32(seed_text.encode()) + 777)
    yield dict(criteria), {k: k for k in keys}
    seen = {tuple(keys)}
    made = 1
    guard = 0
    while made < PERMS_V2 and guard < 50:
        guard += 1
        order = keys[:]
        prng.shuffle(order)
        if tuple(order) in seen:
            continue
        seen.add(tuple(order))
        yield ({keys[j]: criteria[order[j]] for j in range(len(keys))},
               {keys[j]: order[j] for j in range(len(keys))})
        made += 1


def _decide_v2(instructions, criteria, qtype, state, v2):
    if qtype == "choice":
        keys = list(criteria.keys())
        base_q = {"type": "choice", "instructions": instructions,
                  "criteria": dict(criteria)}
    else:
        keys = list(criteria)
        base_q = {"type": "score", "instructions": instructions,
                  "criteria": list(criteria)}
    state = state or instructions[:200]
    qconf = v2["qtypes"][qtype]
    weights = {k: float(v) for k, v in qconf.get("weights", {}).items()}
    qhat = float(qconf.get("conformal_qhat", 1.0))
    alpha = float(qconf.get("alpha", v2.get("alpha", 0.10)))
    min_prob = float(qconf.get("decide_min_prob", 0.0))

    beaconf = v2.get("backends", {})

    def _temp(be_id):
        try:
            return float(beaconf[be_id][qtype]["temperature"])
        except Exception:
            return 1.0

    def _cal(be, ans, crit_keys, perm_of=None):
        raw = _probs_of(ans, crit_keys)
        if raw is None:
            return None
        if perm_of:
            raw = {perm_of.get(k, k): v for k, v in raw.items()}
        return _cal_T(raw, _temp(be["id"]))

    def _avg(prob_list):
        acc = {}
        for p in prob_list:
            for k in keys:
                acc[k] = acc.get(k, 0.0) + p.get(k, 0.0)
        avg = {k: acc[k] / len(prob_list) for k in keys}
        z = sum(avg.values())
        return {k: v / z for k, v in avg.items()} if z > 0 else None

    def _combine(live_map):
        if not live_map:
            return None
        wsum = sum(weights.get(b, 0.5) for b in live_map) or 1.0
        comb = {}
        for k in keys:
            v = 1.0
            for b, p in live_map.items():
                v *= max(p.get(k, 1e-12), 1e-12) ** (weights.get(b, 0.5) / wsum)
            comb[k] = v
        z = sum(comb.values())
        return {k: v / z for k, v in comb.items()}

    def _gate(live_map):
        comb = _combine(live_map)
        if comb is None:
            return None, None
        return comb, [k for k, v in comb.items() if v >= 1.0 - qhat]

    # ---- round 1: canonical question to both models, in parallel
    r1 = {}

    def _go1(be):
        r1[be["id"]] = ask_one(be, base_q, state)
    threads = [threading.Thread(target=_go1, args=(be,)) for be in BACKENDS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    models, live, excluded = {}, {}, []
    prob_lists = {}   # be_id -> [calibrated probs]; grows if we escalate
    for be in BACKENDS:
        ans, lat, err = r1[be["id"]]
        entry = {"latency_ms": lat, "error": err, "raw_choice": None,
                 "probabilities": None}
        probs = None
        if ans and not err:
            probs = _cal(be, ans, keys)
            entry["raw_choice"] = ans.get("choice")
        if probs is not None:
            try:
                rel = bool(beaconf[be["id"]][qtype]["reliable"])
                note = beaconf[be["id"]][qtype].get("reliability_note", "")
            except Exception:
                rel, note = True, "no calibration data"
            if rel:
                prob_lists[be["id"]] = [probs]
                live[be["id"]] = probs
            else:
                entry["excluded"] = f"unreliable vote ({note})"
                excluded.append(be["id"])
            top = max(probs, key=probs.get)
            entry.update({"probabilities": {k: round(v, 4) for k, v in probs.items()},
                          "choice": top, "confidence": round(probs[top], 4)})
        models[be["id"]] = entry

    # ---- fast lane (choice only): if round 1 already certifies — conformal
    # singleton above the certified floor, with BOTH models' argmax on the
    # same pick — permutations cannot change the verdict (simulation on the
    # permutation experiment: picks at this bar were stable and correct),
    # so skip them. Anything less certain escalates to full averaging.
    fast_lane = False
    perms_used = 1
    # >5 options is outside the 3-option v3 calibration envelope: the fast
    # lane is disabled there, so such questions always get full permutation
    # averaging (the conformal singletons they produce are extrapolations).
    if qtype == "choice" and len(live) == 2 and len(keys) <= 5:
        comb1, pset1 = _gate(live)
        if (comb1 is not None and len(pset1) == 1
                and comb1[pset1[0]] >= min_prob
                and all(max(p, key=p.get) == pset1[0] for p in live.values())):
            fast_lane = True

    # ---- escalation: remaining permutations in ONE batched request/model
    if qtype == "choice" and not fast_lane and prob_lists:
        variants = list(_perm_variants(criteria, instructions))[1:]
        if variants:
            perms_used = PERMS_V2

            def _go2(be):
                bid = be["id"]
                if bid not in prob_lists:
                    return
                qs = {f"p{j}": {"type": "choice", "instructions": instructions,
                                "criteria": crit}
                      for j, (crit, _) in enumerate(variants)}
                answers, blat, berr = ask_batch(be, qs, state)
                got = []
                if not berr and answers:
                    for j, (crit, perm_of) in enumerate(variants):
                        a = answers.get(f"p{j}")
                        if a:
                            p = _cal(be, a, list(crit.keys()), perm_of)
                            if p is not None:
                                got.append(p)
                if not got:   # batch failed -> sequential fallback
                    for crit, perm_of in variants:
                        a, l1, e1 = ask_one(be, {"type": "choice",
                                                 "instructions": instructions,
                                                 "criteria": crit}, state)
                        blat += l1
                        if a and not e1:
                            p = _cal(be, a, list(crit.keys()), perm_of)
                            if p is not None:
                                got.append(p)
                if got:
                    prob_lists[bid].extend(got)
                    avg = _avg(prob_lists[bid])
                    if avg is not None:
                        live[bid] = avg
                        top = max(avg, key=avg.get)
                        models[bid].update({
                            "probabilities": {k: round(v, 4) for k, v in avg.items()},
                            "choice": top, "confidence": round(avg[top], 4),
                            "latency_ms": models[bid]["latency_ms"] + blat})
            threads = [threading.Thread(target=_go2, args=(be,)) for be in BACKENDS]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

    result = {"qtype": qtype, "policy": v2.get("generation", "v2"), "models": models,
              "abstained": False, "excluded_votes": excluded, "confidence": None,
              "coverage_target": round(1.0 - alpha, 3),
              "weights": weights,
              "perms": perms_used, "fast_lane": fast_lane}
    if qtype == "choice" and len(keys) > 5:
        result["outside_calibrated_envelope"] = True
        result["envelope_note"] = ("more than 5 options: outside the 3-option "
                                    "calibration envelope; fast lane disabled, "
                                    "full permutation averaging used")

    if live:
        wsum = sum(weights.get(b, 0.5) for b in live) or 1.0
        comb = {}
        for k in keys:
            v = 1.0
            for b, p in live.items():
                v *= max(p.get(k, 1e-12), 1e-12) ** (weights.get(b, 0.5) / wsum)
            comb[k] = v
        z = sum(comb.values())
        comb = {k: v / z for k, v in comb.items()}
        thr = 1.0 - qhat
        pset = [k for k, v in comb.items() if v >= thr]
        result["backend"] = ("consensus:" + "+".join(sorted(live)) if len(live) == 2
                              else f"single:{next(iter(live))}")
        result["combined_probabilities"] = {k: round(v, 4) for k, v in comb.items()}
        result["prediction_set"] = pset
        if len(pset) == 1 and comb[pset[0]] >= min_prob:
            result.update({"agreement": len(live) == 2 and
                           len({max(p, key=p.get) for p in live.values()}) == 1,
                           "decision": pset[0],
                           "confidence": round(comb[pset[0]], 4),
                           "status": "decided",
                           "reason": f"conformal singleton above certified floor "
                                     f"{min_prob:.2f} at {1.0 - alpha:.0%} coverage target "
                                     f"(stacked weights {weights}, "
                                     f"{result['perms']} permutation(s)/model"
                                     f"{'; fast lane — round-1 certified, both models agreed' if fast_lane else ''})"})
        elif len(pset) == 1:
            result.update({"agreement": False, "decision": None,
                           "status": "abstain", "abstained": True,
                           "reason": f"conformal set narrowed to {pset} but top "
                                     f"probability {comb[pset[0]]:.2f} is below the "
                                     f"certified floor {min_prob:.2f}; abstaining"})
        else:
            result.update({"agreement": False, "decision": None,
                           "status": "abstain", "abstained": True,
                           "reason": f"conformal set {pset} is not a singleton at "
                                     f"{1.0 - alpha:.0%} coverage target; abstaining "
                                     f"rather than guessing"})
    else:
        answered = [b for b, m in models.items() if m.get("choice")]
        if answered:
            result.update({"backend": "consensus:" + "+".join(answered),
                           "agreement": None, "decision": None,
                           "confidence": None, "status": "abstain",
                           "abstained": True,
                           "reason": f"all answering models excluded as unreliable "
                                     f"for {qtype} ({', '.join(excluded)}); abstaining"})
        else:
            fb = c_fallback(instructions, keys, mode=qtype)
            result.update({"backend": "c-fallback", "agreement": None,
                           "decision": fb.get("choice"), "confidence": 0.5,
                           "status": "fallback",
                           "reason": fb.get("reason", ""),
                           "note": "both model backends unreachable; compiled C heuristic answered"})
    _archive(result, instructions)
    return result


def _decide_v1(instructions, criteria, qtype="choice", state=""):
    """Policy v1 (legacy): per-model calibrated argmax + agreement rules."""
    if qtype == "choice":
        keys = list(criteria.keys())
        question = {"type": "choice", "instructions": instructions,
                    "criteria": dict(criteria)}
    else:
        keys = list(criteria)
        question = {"type": "score", "instructions": instructions,
                    "criteria": list(criteria)}
    state = state or instructions[:200]

    results = {}
    def _go(be):
        ans, lat, err = ask_one(be, question, state)
        results[be["id"]] = (ans, lat, err)
    threads = [threading.Thread(target=_go, args=(be,)) for be in BACKENDS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    models = {}
    live = []
    excluded = []
    for be in BACKENDS:
        ans, lat, err = results[be["id"]]
        entry = {"latency_ms": lat, "error": err, "raw_choice": None,
                 "probabilities": None}
        if ans and not err:
            raw_p = _probs_of(ans, keys)
            if raw_p:
                cal_p = calibrate(raw_p, be["id"], qtype)
                pred = max(cal_p, key=lambda k: cal_p[k])
                entry.update({"raw_choice": ans.get("choice"),
                              "probabilities": {k: round(v, 4) for k, v in cal_p.items()},
                              "choice": pred, "confidence": round(cal_p[pred], 4)})
                ok, why = _reliable(be["id"], qtype)
                if ok:
                    live.append((be["id"], pred, cal_p[pred]))
                else:
                    entry["excluded"] = f"unreliable vote ({why})"
                    excluded.append(be["id"])
        models[be["id"]] = entry

    result = {"qtype": qtype, "models": models, "abstained": False,
              "excluded_votes": excluded, "confidence": None}
    if len(live) == 2:
        (id1, p1, c1), (id2, p2, c2) = live
        result["backend"] = f"consensus:{id1}+{id2}"
        if p1 == p2:
            combined = 1.0 - (1.0 - c1) * (1.0 - c2)
            result.update({"agreement": True, "decision": p1,
                           "confidence": round(combined, 4),
                           "status": "decided",
                           "reason": f"both models chose {p1}; agreement combine "
                                     f"(optimistic bound — models not proven independent; "
                                     f"v2 policy supersedes this)"})
            if combined < ABSTAIN_BELOW:
                result.update({"decision": None, "status": "abstain",
                               "abstained": True,
                               "reason": f"agreement but combined confidence {combined:.2f} < {ABSTAIN_BELOW}"})
        else:
            result["agreement"] = False
            if max(c1, c2) >= CONTEST_WIN:
                winner = p1 if c1 >= c2 else p2
                wc = max(c1, c2)
                result.update({"decision": winner, "confidence": round(wc, 4),
                               "status": "contested-decided",
                               "reason": f"models disagreed ({p1} vs {p2}); "
                                         f"{winner} wins on strong calibrated confidence {wc:.2f}"})
            else:
                result.update({"decision": None, "status": "contested-abstain",
                               "abstained": True,
                               "reason": f"models disagreed ({p1} vs {p2}) with no strong "
                                         f"winner ({c1:.2f} vs {c2:.2f}); abstaining"})
    elif len(live) == 1:
        bid, pred, conf = live[0]
        result["backend"] = f"single:{bid}"
        result["agreement"] = None
        why_single = (f"{bid} is the only reliable vote "
                      f"({', '.join(excluded)} excluded as unreliable)"
                      if excluded else f"only {bid} reachable")
        if conf >= ABSTAIN_BELOW:
            result.update({"decision": pred, "confidence": round(conf, 4),
                           "status": "decided",
                           "reason": f"{why_single}; decided on its calibrated answer"})
        else:
            result.update({"decision": None, "status": "abstain", "abstained": True,
                           "reason": f"{why_single} and its confidence "
                                     f"{conf:.2f} < {ABSTAIN_BELOW}"})
    else:
        answered = [bid for bid, m in models.items() if m.get("choice")]
        if answered:
            # Models are reachable but their votes are unreliable for this
            # question type — abstain rather than guess or use the heuristic.
            result.update({"backend": "consensus:" + "+".join(answered),
                           "agreement": None, "decision": None,
                           "confidence": None, "status": "abstain",
                           "abstained": True,
                           "reason": f"all answering models excluded as unreliable "
                                     f"for {qtype} ({', '.join(excluded)}); abstaining"})
        else:
            fb = c_fallback(instructions, keys, mode=qtype)
            result.update({"backend": "c-fallback", "agreement": None,
                           "decision": fb.get("choice"), "confidence": 0.5,
                           "status": "fallback",
                           "reason": fb.get("reason", ""),
                           "note": "both model backends unreachable; compiled C heuristic answered"})
    _archive(result, instructions)
    return result


def consult_free_text(task, config=None):
    """Free-text hard-mode consult (rebuilt 2026-10-04).

    Now
    frames the task as a proceed / verify-first / stop-and-ask judgment and
    runs the structured consensus. Returns ((out, backend_id), report) for
    backward compatibility with older callers."""
    scrutiny = {
        "proceed": "Proceed now: clear, low-risk, reversible, well-specified",
        "verify-first": "Verify first: check facts/data/permissions before acting",
        "stop-and-ask": "Stop and ask the human: ambiguous, high-risk or irreversible",
    }
    instructions = ("Hard-mode review — maximum scrutiny. Judge how this task "
                    f"must be handled. Task: {task}")
    res = decide_structured(instructions, scrutiny, qtype="choice")
    out = {"tier": "hard", "handling": res.get("decision"),
           "status": res.get("status"), "confidence": res.get("confidence"),
           "prediction_set": res.get("prediction_set"),
           "reason": res.get("reason"), "policy": res.get("policy"),
           "fast_lane": res.get("fast_lane"), "perms": res.get("perms")}
    models = res.get("models", {})
    choices = {b: m.get("choice") for b, m in models.items() if m.get("choice")}
    agreement = None
    if len(choices) == 2:
        agreement = {"models_compared": sorted(choices),
                     "agree": len(set(choices.values())) == 1,
                     "choices": choices}
    report = {"primary_backend": res.get("backend"), "agreement": agreement,
              "laya_real": "laya" in choices, "verdict_real": "verdict" in choices}
    return (out, res.get("backend")), report


def _archive(result, task):
    try:
        os.makedirs(DECISIONS_DIR, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        name = f"{ts}-{abs(hash(task)) % 100000:05d}.json"
        with open(os.path.join(DECISIONS_DIR, name), "w", encoding="utf-8") as fh:
            json.dump({"task": task[:500], "result": result}, fh, indent=2)
    except Exception:
        pass


def log_consult(task, backend, extra=""):
    try:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        snippet = " ".join(str(task).split())[:80]
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(f"{ts} | backend={backend} | tier=hard | {extra}task={snippet}\n")
    except Exception:
        pass
