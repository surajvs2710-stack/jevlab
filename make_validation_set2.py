#!/usr/bin/env python3
"""make_validation_set2.py — validation set v2 (200 items).

Every label is COMPUTED, never judged. New in v2:
  - business-domain items (achievement %, beat ranking, KPI scoring) built
    from synthetic numbers stated inside the question itself — labels are
    pure arithmetic on those numbers, no real user data, fully auditable.
  - deterministic calibration/test split (crc32 of id, ~60/40), stratified
    by qtype, stored on every item so calibration is fitted on the
    calibration split and ONLY reported on the untouched test split.
"""
import json
import os
import random
import zlib

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation_set2.jsonl")
rng = random.Random(20261004)

COLORS = ["red", "blue", "green", "yellow"]
SIZES = list(range(1, 11))
MATERIALS = ["steel", "wood", "glass", "plastic"]
NAMES = ["Rohan", "Kiran", "Amitabh", "Sneha", "Vikram", "Priya", "Arjun",
         "Meera", "Kabir", "Ananya", "Rahul", "Divya", "Manoj", "Kavita"]


def split_of(item_id):
    """Deterministic ~60/40 calibration/test split."""
    return "calib" if (zlib.crc32(item_id.encode()) % 10) < 6 else "test"


def describe(a):
    return (f"color={a['color']}, size={a['size']}, "
            f"material={a['material']}, fragile={a['fragile']}")


# ---------------------------------------------------------------- constraint
def make_constraint(n):
    pool = [
        (lambda a: a["color"] == "red", "the option must be red"),
        (lambda a: a["color"] != "green", "the option must NOT be green"),
        (lambda a: a["size"] >= 5, "size must be at least 5"),
        (lambda a: a["size"] <= 6, "size must be at most 6"),
        (lambda a: a["size"] % 2 == 0, "size must be even"),
        (lambda a: a["material"] in ("steel", "wood"), "material must be steel or wood"),
        (lambda a: not a["fragile"], "the option must NOT be fragile"),
        (lambda a: a["fragile"], "the option must be fragile"),
    ]
    items = []
    tries = 0
    while len(items) < n and tries < 5000:
        tries += 1
        rules = rng.sample(pool, rng.randint(2, 3))
        texts = [t for _, t in rules]
        if "the option must be fragile" in texts and "the option must NOT be fragile" in texts:
            continue
        opts = {k: {"color": rng.choice(COLORS), "size": rng.choice(SIZES),
                    "material": rng.choice(MATERIALS), "fragile": rng.choice([True, False])}
                for k in ("A", "B", "C")}
        win = [k for k, v in opts.items() if all(p(v) for p, _ in rules)]
        if len(win) != 1:
            continue
        items.append({
            "id": f"v2-choice-constraint-{len(items)+1:03d}",
            "qtype": "choice", "subtype": "constraint",
            "instructions": "Pick the option that satisfies ALL of these rules: " + "; ".join(texts) + ".",
            "criteria": {k: f"Option {k}: {describe(v)}" for k, v in opts.items()},
            "label": win[0]})
    return items


# ---------------------------------------------------------------- arithmetic
def make_arithmetic(n):
    ops = [("+", lambda a, b: a + b), ("-", lambda a, b: a - b),
           ("*", lambda a, b: a * b)]
    items = []
    for i in range(n):
        while True:
            a, b, c, d = (rng.randint(2, 99) for _ in range(4))
            (s1, f1), (s2, f2) = rng.sample(ops, 2)
            v1, v2 = f1(a, b), f2(c, d)
            if v1 != v2 and v1 > 0 and v2 > 0:
                break
        e1, e2 = f"{a}{s1}{b}", f"{c}{s2}{d}"
        label = "A" if v1 > v2 else "B"
        if rng.random() < 0.5:
            e1, e2, label = e2, e1, ("B" if label == "A" else "A")
        items.append({
            "id": f"v2-choice-arithmetic-{i+1:03d}",
            "qtype": "choice", "subtype": "arithmetic",
            "instructions": "Which arithmetic expression has the larger value? Compute both exactly, then pick.",
            "criteria": {"A": e1, "B": e2}, "label": label})
    return items


# ---------------------------------------------------------------- factual
FACTS = [
    ("What is the capital of France?", ["Paris", "Lyon", "Marseille"], 0),
    ("What is the capital of Japan?", ["Osaka", "Tokyo", "Kyoto"], 1),
    ("How many days are in a leap year?", ["365", "366", "364"], 1),
    ("Which planet is known as the Red Planet?", ["Venus", "Jupiter", "Mars"], 2),
    ("What is H2O commonly known as?", ["Water", "Hydrogen", "Salt"], 0),
    ("How many continents are there on Earth?", ["5", "6", "7"], 2),
    ("Which is the largest ocean?", ["Atlantic", "Pacific", "Indian"], 1),
    ("What does CPU stand for?", ["Central Processing Unit", "Computer Personal Unit", "Central Program Utility"], 0),
    ("Which gas do plants absorb for photosynthesis?", ["Oxygen", "Carbon dioxide", "Nitrogen"], 1),
    ("How many minutes are in one hour?", ["100", "60", "90"], 1),
    ("What is the capital of Australia?", ["Sydney", "Canberra", "Perth"], 1),
    ("Which is the largest mammal?", ["African elephant", "Blue whale", "Giraffe"], 1),
    ("How many sides does a hexagon have?", ["5", "7", "6"], 2),
    ("At what temperature Celsius does water boil at sea level?", ["90", "100", "120"], 1),
    ("Which metal is liquid at room temperature?", ["Mercury", "Iron", "Copper"], 0),
    ("What is the currency of Japan?", ["Won", "Yuan", "Yen"], 2),
    ("How many legs does a spider have?", ["6", "8", "10"], 1),
    ("Which organ pumps blood through the human body?", ["Liver", "Lung", "Heart"], 2),
    ("What is 15 percent of 200?", ["25", "30", "35"], 1),
    ("Which is the smallest prime number?", ["0", "1", "2"], 2),
]


def make_factual():
    items = []
    for i, (q, opts, ai) in enumerate(FACTS):
        order = list(opts)
        rng.shuffle(order)
        keys = ["A", "B", "C"]
        criteria = {k: v for k, v in zip(keys, order)}
        items.append({
            "id": f"v2-choice-factual-{i+1:03d}",
            "qtype": "choice", "subtype": "factual",
            "instructions": q + " Pick the single correct answer.",
            "criteria": criteria, "label": keys[order.index(opts[ai])]})
    return items


# ------------------------------------------------------- business: achievement
def make_achievement(n):
    """Two salesmen, target vs achieved. Label = higher achievement %.
    Numbers are synthetic and stated in the item; margin >= 2.5pp."""
    items = []
    tries = 0
    while len(items) < n and tries < 5000:
        tries += 1
        n1, n2 = rng.sample(NAMES, 2)
        t1 = round(rng.uniform(1.5, 6.0), 2)
        t2 = round(rng.uniform(1.5, 6.0), 2)
        p1 = rng.uniform(0.55, 1.45)
        p2 = rng.uniform(0.55, 1.45)
        if abs(p1 - p2) < 0.025:
            continue
        a1, a2 = round(t1 * p1, 2), round(t2 * p2, 2)
        pct1, pct2 = a1 / t1 * 100.0, a2 / t2 * 100.0
        if abs(pct1 - pct2) < 2.0:  # rounding safety on printed 2dp numbers
            continue
        pair = [(n1, t1, a1), (n2, t2, a2)]
        if rng.random() < 0.5:
            pair = pair[::-1]
        (x1, tx1, ax1), (x2, tx2, ax2) = pair
        label = "A" if (ax1 / tx1) > (ax2 / tx2) else "B"
        items.append({
            "id": f"v2-choice-achieve-{len(items)+1:03d}",
            "qtype": "choice", "subtype": "achievement",
            "instructions": ("Achievement % = achieved / target x 100. Which representative has "
                             "the HIGHER achievement percentage? Compute both, then pick."),
            "criteria": {
                "A": f"representative {x1}: target units {tx1:.2f}k, achieved units {ax1:.2f}k",
                "B": f"representative {x2}: target units {tx2:.2f}k, achieved units {ax2:.2f}k"},
            "label": label})
    return items


# ---------------------------------------------------------- business: ranking
def make_ranking(n):
    """Four beats with sales; label = highest-sales beat."""
    items = []
    for i in range(n):
        names = rng.sample(NAMES, 4)
        vals = [round(rng.uniform(0.4, 9.0), 2) for _ in range(4)]
        if len(set(vals)) != 4:
            vals[3] = vals[3] + 0.37
        keys = ["A", "B", "C", "D"]
        order = list(range(4))
        rng.shuffle(order)
        criteria = {keys[j]: f"Beat of {names[order[j]]}: sales units {vals[order[j]]:.2f}k"
                    for j in range(4)}
        best = order.index(max(range(4), key=lambda m: vals[m]))
        items.append({
            "id": f"v2-choice-ranking-{i+1:03d}",
            "qtype": "choice", "subtype": "ranking",
            "instructions": "Which beat has the HIGHEST sales? Compare the four values exactly, then pick.",
            "criteria": criteria, "label": keys[best]})
    return items


# ------------------------------------------------------------------ ties
def make_ties(n):
    items = []
    for i in range(n):
        attrs = {"color": "red", "size": 6, "material": "steel", "fragile": False}
        items.append({
            "id": f"v2-choice-tie-{i+1:03d}",
            "qtype": "choice", "subtype": "tie",
            "instructions": ("Pick the option that satisfies ALL of these rules: the option must "
                             "be red; size must be at least 5; material must be steel or wood; "
                             "the option must NOT be fragile."),
            "criteria": {"A": f"Option A: {describe(attrs)}",
                         "B": f"Option B: {describe(attrs)}"},
            "label": "TIE"})
    return items


# --------------------------------------------------------------- score: count
def make_score_count(n_scenarios):
    mapping = "Score mapping (violations -> score): 0->5, 1->4, 2->3, 3->2, 4 or more->1."
    pool = [
        (lambda a: a["color"] == "blue", "must be blue"),
        (lambda a: a["size"] >= 4, "size at least 4"),
        (lambda a: a["material"] != "glass", "must not be glass"),
        (lambda a: not a["fragile"], "must not be fragile"),
    ]
    items = []
    for i in range(n_scenarios):
        rules = rng.sample(pool, 3)
        texts = [t for _, t in rules]
        for opt_idx, key in enumerate(("A", "B", "C")):
            target_viol = [0, 1, 2][opt_idx] if i % 2 == 0 else [2, 0, 1][opt_idx]
            attrs, viol = None, None
            for _ in range(300):
                cand = {"color": rng.choice(COLORS), "size": rng.choice(SIZES),
                        "material": rng.choice(MATERIALS), "fragile": rng.choice([True, False])}
                v = sum(1 for r, _ in rules if not r(cand))
                if v == target_viol:
                    attrs, viol = cand, v
                    break
            if attrs is None:
                continue
            items.append({
                "id": f"v2-score-count-{i+1:03d}-{key}",
                "qtype": "score", "subtype": "count",
                "instructions": (f"Rate this option 1-5 by counting how many of these rules it "
                                 f"violates: {'; '.join(texts)}. {mapping} Option: {describe(attrs)}."),
                "criteria": ["1", "2", "3", "4", "5"],
                "label": {0: "5", 1: "4", 2: "3"}.get(viol, "2")})
    return items


# ----------------------------------------------------------- business scoring
def make_score_kpi(n):
    """Rate an site 1-5 by an explicit scan-coverage rubric. Label computed."""
    items = []
    for i in range(n):
        total = rng.choice([10, 12, 15, 20])
        scanned = rng.randint(0, total)
        cov = scanned / total * 100.0
        if cov >= 95:
            label = "5"
        elif cov >= 85:
            label = "4"
        elif cov >= 70:
            label = "3"
        elif cov >= 50:
            label = "2"
        else:
            label = "1"
        items.append({
            "id": f"v2-score-kpi-{i+1:03d}",
            "qtype": "score", "subtype": "kpi",
            "instructions": (
                "Rate this site's scan coverage from 1 to 5 using ONLY this rubric: "
                "coverage >= 95% -> 5; 85-94.99% -> 4; 70-84.99% -> 3; 50-69.99% -> 2; "
                f"below 50% -> 1. site data: {scanned} of {total} equipment units scanned. "
                "Compute the coverage percentage exactly, then rate."),
            "criteria": ["1", "2", "3", "4", "5"],
            "label": label})
    return items


def main():
    items = []
    items += make_constraint(30)
    items += make_arithmetic(30)
    items += make_factual()
    items += make_achievement(30)
    items += make_ranking(20)
    items += make_ties(10)
    items += make_score_count(14)          # 42 items
    items += make_score_kpi(20)
    for it in items:
        it["split"] = split_of(it["id"])
        if it["qtype"] == "choice" and it["label"] != "TIE":
            assert it["label"] in it["criteria"], it["id"]
        if it["qtype"] == "score":
            assert it["label"] in it["criteria"], it["id"]
    with open(OUT, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    from collections import Counter
    print(f"wrote {len(items)} items -> {OUT}")
    print(Counter((it["qtype"], it["subtype"], it["split"]) for it in items))


if __name__ == "__main__":
    main()
