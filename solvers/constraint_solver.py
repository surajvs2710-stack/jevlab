"""Deterministic constraint solver (stdlib only).

Parses instructions like:
  'material must be steel or wood; size must be at most 6; size must be even;
   the option must be red; the option must NOT be fragile'
and criteria like:
  'Option A: color=blue, size=2, material=steel, fragile=True'

Returns the unique satisfying option key, or None if zero or multiple satisfy.

Type contract (fail-closed, never raises on bad input):
  - solve(instructions, criteria): instructions must be str, criteria must be a
    dict of key -> criterion string. Wrong-typed inputs return None.
  - satisfies(instructions, attrs_or_text): the second argument may be either a
    raw criterion string (parsed via parse_criterion) or a pre-parsed dict.
    Wrong-typed inputs return False.
  - Empty / whitespace-only / unparseable instructions yield zero predicates;
    solve then returns None and satisfies returns False (abstain, never a
    vacuous 'satisfies').
  - Unknown rules are intended fail-closed: an unrecognized rule makes every
    option unsatisfy, so solve returns None (abstain) rather than guessing.
"""
import re


def parse_criterion(text):
    """Parse 'Option A: color=blue, size=2, material=steel, fragile=True' -> dict.

    Non-str input returns {} (no attributes), so callers never crash on it.
    """
    if not isinstance(text, str):
        return {}
    # strip leading 'Option X:' if present
    s = text.strip()
    m = re.match(r'^Option\s+[A-Z]\s*:\s*', s, flags=re.IGNORECASE)
    if m:
        s = s[m.end():]
    attrs = {}
    for part in s.split(','):
        part = part.strip()
        if not part or '=' not in part:
            continue
        k, v = part.split('=', 1)
        k = k.strip().lower()
        v = v.strip()
        if k == 'size':
            try:
                attrs[k] = int(v)
            except ValueError:
                try:
                    f = float(v)
                    attrs[k] = int(f) if f.is_integer() else f
                except ValueError:
                    attrs[k] = v.lower()
        elif k == 'fragile':
            low = v.lower()
            if low == 'true':
                attrs[k] = True
            elif low == 'false':
                attrs[k] = False
            else:
                attrs[k] = v
        else:
            attrs[k] = v.lower()
    return attrs


def _parse_rules(instructions):
    """Return list of predicate functions attrs->bool.

    Returns None for non-str input; [] for str input with no rules
    (callers treat both as 'no valid predicates' -> abstain).
    """
    if not isinstance(instructions, str):
        return None
    text = instructions.strip()
    # remove preamble up to colon if it contains 'rules:'
    # e.g. 'Pick the option that satisfies ALL of these rules: ...'
    low = text.lower()
    if 'rules:' in low:
        idx = low.index('rules:')
        text = text[idx + len('rules:'):].strip()
    # strip trailing period
    # split on ';'
    raw_rules = [r.strip().rstrip('.') for r in text.split(';')]
    raw_rules = [r for r in raw_rules if r]

    predicates = []
    for rule in raw_rules:
        rl = rule.strip()
        rlow = rl.lower()

        # --- fragile ---
        # the option must NOT be fragile / must not be fragile
        if re.search(r'\bmust\s+not\s+be\s+fragile\b', rlow):
            predicates.append(lambda a: a.get('fragile') is False)
            continue
        if re.search(r'\bmust\s+be\s+fragile\b', rlow):
            predicates.append(lambda a: a.get('fragile') is True)
            continue
        # generic NOT fragile without 'be'? e.g. 'must NOT be fragile' covered

        # --- size numeric comparisons ---
        m = re.search(r'size\s+must\s+be\s+at\s+most\s+(-?\d+)', rlow)
        if m:
            n = int(m.group(1))
            predicates.append(lambda a, n=n: isinstance(a.get('size'), (int, float)) and a['size'] <= n)
            continue
        m = re.search(r'size\s+must\s+be\s+at\s+least\s+(-?\d+)', rlow)
        if m:
            n = int(m.group(1))
            predicates.append(lambda a, n=n: isinstance(a.get('size'), (int, float)) and a['size'] >= n)
            continue
        m = re.search(r'size\s+must\s+be\s+greater\s+than\s+(-?\d+)', rlow)
        if m:
            n = int(m.group(1))
            predicates.append(lambda a, n=n: isinstance(a.get('size'), (int, float)) and a['size'] > n)
            continue
        m = re.search(r'size\s+must\s+be\s+less\s+than\s+(-?\d+)', rlow)
        if m:
            n = int(m.group(1))
            predicates.append(lambda a, n=n: isinstance(a.get('size'), (int, float)) and a['size'] < n)
            continue
        m = re.search(r'size\s+must\s+be\s+(-?\d+)\s*$', rlow)
        if m:
            n = int(m.group(1))
            predicates.append(lambda a, n=n: a.get('size') == n)
            continue

        # size even/odd
        if re.search(r'size\s+must\s+be\s+even\b', rlow):
            predicates.append(lambda a: isinstance(a.get('size'), (int, float)) and int(a['size']) % 2 == 0)
            continue
        if re.search(r'size\s+must\s+be\s+odd\b', rlow):
            predicates.append(lambda a: isinstance(a.get('size'), (int, float)) and int(a['size']) % 2 == 1)
            continue

        # --- material NOT ---
        m = re.search(r'material\s+must\s+not\s+be\s+([a-z]+)', rlow)
        if m:
            val = m.group(1)
            predicates.append(lambda a, val=val: a.get('material') != val)
            continue
        # --- material must be X or Y [or Z] ---
        m = re.search(r'material\s+must\s+be\s+(.+)$', rlow)
        if m:
            vals = [v.strip().lower() for v in re.split(r'\s+or\s+', m.group(1).strip()) if v.strip()]
            vals_set = set(vals)
            predicates.append(lambda a, s=vals_set: a.get('material') in s)
            continue

        # --- color via 'the option must ...' ---
        # NOT be <color>
        m = re.search(r'(?:the\s+option|option|color)\s+must\s+not\s+be\s+([a-z]+)', rlow)
        if m:
            val = m.group(1)
            # 'fragile' already handled; if val == fragile handled above
            predicates.append(lambda a, val=val: a.get('color') != val)
            continue
        # must be <color> or <color>...
        m = re.search(r'(?:the\s+option|option)\s+must\s+be\s+(.+)$', rlow)
        if m:
            rest = m.group(1).strip()
            if rest in ('fragile', 'not fragile'):
                continue  # handled
            vals = [v.strip().lower() for v in re.split(r'\s+or\s+', rest) if v.strip()]
            # filter out fragile tokens if mixed? not expected
            vals_set = set(vals)
            predicates.append(lambda a, s=vals_set: a.get('color') in s)
            continue
        # color must be / must not be explicit
        m = re.search(r'color\s+must\s+not\s+be\s+([a-z]+)', rlow)
        if m:
            val = m.group(1)
            predicates.append(lambda a, val=val: a.get('color') != val)
            continue
        m = re.search(r'color\s+must\s+be\s+(.+)$', rlow)
        if m:
            vals = [v.strip().lower() for v in re.split(r'\s+or\s+', m.group(1).strip()) if v.strip()]
            vals_set = set(vals)
            predicates.append(lambda a, s=vals_set: a.get('color') in s)
            continue

        # Fallback: unknown rule -> always-False predicate. Intended fail-closed /
        # abstain behavior: one unrecognized rule makes every option unsatisfy,
        # so solve returns None instead of guessing past it.
        def _unknown(a):
            return False
        predicates.append(_unknown)

    return predicates


def satisfies(instructions, attrs_or_text):
    """True iff the option satisfies ALL rules in instructions.

    attrs_or_text may be a pre-parsed dict (from parse_criterion) or a raw
    criterion string, which is parsed here. Wrong-typed input, or
    instructions with zero parsed rules, returns False (fail closed).
    """
    preds = _parse_rules(instructions)
    if not preds:
        return False
    if isinstance(attrs_or_text, str):
        attrs = parse_criterion(attrs_or_text)
    elif isinstance(attrs_or_text, dict):
        attrs = attrs_or_text
    else:
        return False
    return all(p(attrs) for p in preds)


def solve(instructions, criteria):
    """criteria: dict key -> criterion string. Returns unique key or None.

    Returns None (abstain) for wrong-typed input, empty/unparseable
    instructions, zero satisfying options, or more than one.
    """
    preds = _parse_rules(instructions)
    if not preds or not isinstance(criteria, dict):
        return None
    satisfying = []
    for key in sorted(criteria.keys()):
        if not isinstance(criteria[key], str):
            continue  # malformed criterion: cannot satisfy
        attrs = parse_criterion(criteria[key])
        if all(p(attrs) for p in preds):
            satisfying.append(key)
    if len(satisfying) == 1:
        return satisfying[0]
    return None


if __name__ == '__main__':
    # quick self-test
    instr = "Pick the option that satisfies ALL of these rules: material must be steel or wood; size must be at most 6; size must be even."
    crit = {"A": "Option A: color=blue, size=2, material=steel, fragile=True",
            "B": "Option B: color=red, size=5, material=glass, fragile=False",
            "C": "Option C: color=yellow, size=10, material=plastic, fragile=True"}
    print(solve(instr, crit))
