"""Deterministic solvers for 'arithmetic' and 'ranking' subtypes (validation_set3).

Stdlib only. No eval(). Returns a label key (e.g. 'A') or None on
tie / unparsable input.
"""
import ast
import re
from fractions import Fraction

# ---------- arithmetic ----------

_OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
        ast.USub: lambda a: -a, ast.UAdd: lambda a: +a}

def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return Fraction(node.value).limit_denominator(10**9)
        raise ValueError("bad constant")
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"unsupported node: {type(node).__name__}")

_PCT_RE = re.compile(r"^\s*([\d.]+)\s*%\s*of\s*([\d.]+)\s*$", re.I)

def eval_arithmetic(text):
    """Evaluate an arithmetic option string to a Fraction, or None."""
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    m = _PCT_RE.match(s)
    if m:
        try:
            return Fraction(m.group(1)) / 100 * Fraction(m.group(2))
        except Exception:
            return None
    s2 = s.replace("x", "*").replace("X", "*").replace(",", "")
    try:
        tree = ast.parse(s2, mode="eval")
        return _eval_node(tree)
    except Exception:
        return None

def solve_arithmetic(instructions, criteria):
    """criteria: dict label->expression string. Returns winning label or None."""
    if not isinstance(criteria, dict) or not criteria:
        return None
    instr = str(instructions or "").lower()
    want_min = any(k in instr for k in ("smaller", "smallest", "lowest", "least", "minimum"))
    vals = {}
    for k, v in criteria.items():
        val = eval_arithmetic(v)
        if val is None:
            return None
        vals[k] = val
    if not vals:
        return None
    target = min(vals.values()) if want_min else max(vals.values())
    winners = [k for k, v in vals.items() if v == target]
    return winners[0] if len(winners) == 1 else None

# ---------- ranking ----------

_NUM_RE = re.compile(r"([\d,]+(?:\.\d+)?)\s*(crore|cr|lakh|lac|l)?", re.I)
_MULT = {"crore": 10_000_000, "cr": 10_000_000, "lakh": 100_000, "lac": 100_000, "l": 100_000}

def parse_value(text):
    """Extract the single numeric value (in rupees) from an option string.
    Handles Rs/commas/lakh/crore. Returns float or None."""
    if text is None:
        return None
    s = str(text)
    m = _NUM_RE.search(s)
    if not m:
        return None
    try:
        num = float(m.group(1).replace(",", ""))
    except ValueError:
        return None
    unit = (m.group(2) or "").lower()
    return num * _MULT.get(unit, 1)

def solve_ranking(instructions, criteria):
    """Returns label with HIGHEST (or LOWEST) value, None on tie/unparsable."""
    if not isinstance(criteria, dict) or not criteria:
        return None
    instr = str(instructions or "")
    want_min = ("LOWEST" in instr or "lowest" in instr or "smallest" in instr.lower())
    vals = {}
    for k, v in criteria.items():
        val = parse_value(v)
        if val is None:
            return None
        vals[k] = val
    if not vals:
        return None
    target = min(vals.values()) if want_min else max(vals.values())
    winners = [k for k, v in vals.items() if v == target]
    return winners[0] if len(winners) == 1 else None

SOLVERS = {"arithmetic": solve_arithmetic, "ranking": solve_ranking}
