"""Deterministic solvers (Python stdlib only) for three ratio shapes.

(a) achievement: each option 'Salesman X: target Rs T lakh, achieved Rs A lakh';
    achievement% = A/T*100 computed exactly with Fraction. Pick HIGHEST or
    LOWEST per the instructions. Returns the option key, or None on an exact
    tie for the extreme (no unique winner).
(b) manday: each option 'X: visited V of S scheduled outlets'; manday earned
    iff V/S >= 70% (exact integer test 10*V >= 7*S). Returns the single
    earner's key, or None if zero or multiple earners.
(c) slab: instructions state one salesman's target/achieved plus slab bands
    (e.g. "110% or above = 'Excellent'; 100-109.99% = 'Good'; 90-99.99% =
    'Average'; below 90% = 'Poor'"). Compute the exact achievement %, derive
    the true slab label from the parsed bands, and return the option key whose
    claim ("X's rating is 'Label'") matches. None if no option matches.
"""
import re
from fractions import Fraction

_NUM = r"(\d+(?:\.\d+)?)"

def _frac(s):
    # exact decimal -> Fraction
    return Fraction(s)

def _instr(item):
    # instructions text, or None if missing/not a string (wrong-shaped input
    # degrades to None rather than raising KeyError/TypeError)
    v = item.get("instructions") if isinstance(item, dict) else None
    return v if isinstance(v, str) else None

def _criteria(item):
    # criteria dict, or None if missing/not a dict
    v = item.get("criteria") if isinstance(item, dict) else None
    return v if isinstance(v, dict) else None

# ---------- (a) achievement ----------
_ACH_OPT = re.compile(
    r"target\s+Rs\s*" + _NUM + r"\s*lakh,\s*achieved\s+Rs\s*" + _NUM + r"\s*lakh",
    re.IGNORECASE)

def solve_achievement(item):
    instr = _instr(item)
    crit = _criteria(item)
    if instr is None or crit is None:
        return None
    want_highest = "HIGHEST" in instr.upper()
    want_lowest = "LOWEST" in instr.upper()
    if want_highest == want_lowest:
        return None  # ambiguous ask
    best_key, best_val, tied = None, None, False
    for key, text in crit.items():
        if not isinstance(text, str):
            return None
        m = _ACH_OPT.search(text)
        if not m:
            return None
        target, achieved = _frac(m.group(1)), _frac(m.group(2))
        if target == 0:
            return None
        val = achieved / target  # exact
        if best_val is None or (want_highest and val > best_val) or (want_lowest and val < best_val):
            best_key, best_val, tied = key, val, False
        elif val == best_val:
            tied = True
    return None if tied else best_key

# ---------- (b) manday ----------
_MANDAY_OPT = re.compile(r"visited\s+(\d+)\s+of\s+(\d+)\s+scheduled", re.IGNORECASE)

def solve_manday(item):
    crit = _criteria(item)
    if crit is None:
        return None
    earners = []
    for key, text in crit.items():
        if not isinstance(text, str):
            return None
        m = _MANDAY_OPT.search(text)
        if not m:
            return None
        v, s = int(m.group(1)), int(m.group(2))
        if s <= 0:
            return None
        if 10 * v >= 7 * s:  # V/S >= 70%, exact
            earners.append(key)
    return earners[0] if len(earners) == 1 else None

# ---------- (c) slab ----------
_SLAB_PERSON = re.compile(
    r"Salesman\s+(\w+):\s*target\s+Rs\s*" + _NUM + r"\s*lakh,\s*achieved\s+Rs\s*" + _NUM + r"\s*lakh",
    re.IGNORECASE)
_BAND_ABOVE = re.compile(_NUM + r"%\s+or above\s*=\s*'([^']+)'", re.IGNORECASE)
_BAND_RANGE = re.compile(_NUM + r"\s*-\s*" + _NUM + r"%\s*=\s*'([^']+)'")
_BAND_BELOW = re.compile(r"below\s+" + _NUM + r"%\s*=\s*'([^']+)'", re.IGNORECASE)
_CLAIM = re.compile(r"rating is\s*'([^']+)'", re.IGNORECASE)

def _true_slab(pct, instr):
    """pct is an exact Fraction percentage (e.g. Fraction(215,2) = 107.5%)."""
    bands = []  # (lo_inclusive Fraction or None, hi_exclusive Fraction or None, label)
    for m in _BAND_ABOVE.finditer(instr):
        bands.append((_frac(m.group(1)), None, m.group(2)))
    for m in _BAND_RANGE.finditer(instr):
        lo, hi = _frac(m.group(1)), _frac(m.group(2))
        # '100-109.99%' means [100, 110): exclusive upper bound is hi rounded up
        # to the next whole percent step implied by the decimal places; using
        # hi + smallest unit keeps exact boundary behaviour (109.99 -> < 110).
        places = len(m.group(2).split(".")[1]) if "." in m.group(2) else 0
        upper = hi + Fraction(1, 10 ** places) if places else hi + 1
        bands.append((lo, upper, m.group(3)))
    for m in _BAND_BELOW.finditer(instr):
        bands.append((None, _frac(m.group(1)), m.group(2)))
    for lo, hi, label in bands:
        if (lo is None or pct >= lo) and (hi is None or pct < hi):
            return label
    return None

def solve_slab(item):
    instr = _instr(item)
    crit = _criteria(item)
    if instr is None or crit is None:
        return None
    m = _SLAB_PERSON.search(instr)
    if not m:
        return None
    target, achieved = _frac(m.group(2)), _frac(m.group(3))
    if target == 0:
        return None
    pct = achieved * 100 / target  # exact Fraction
    true_label = _true_slab(pct, instr)
    if true_label is None:
        return None
    for key, text in crit.items():
        if not isinstance(text, str):
            continue
        c = _CLAIM.search(text)
        if c and c.group(1) == true_label:
            return key
    return None

SOLVERS = {"achievement": solve_achievement, "manday": solve_manday, "slab": solve_slab}

def solve(item):
    if not isinstance(item, dict):
        return None
    fn = SOLVERS.get(item.get("subtype"))
    return fn(item) if fn else None
