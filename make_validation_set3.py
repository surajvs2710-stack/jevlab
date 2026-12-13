#!/usr/bin/env python3
"""make_validation_set3.py — validation set v3: exactly 1,000 items.

Every label is COMPUTED from numbers/facts stated in the item — no human
judgement, no estimates, no real user data (business items are synthetic
numbers with arithmetic labels). Deterministic calib/test split via
crc32(id) (~60/40) so calibration is fitted on calib and honestly reported
on untouched test. 11 subtypes: constraint, arithmetic, factual,
achievement, ranking, slab, manday, tie, score/count, score/kpi,
score/rubric.
"""
import json
import os
import random
import zlib

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation_set3.jsonl")
rng = random.Random(20261005)

COLORS = ["red", "blue", "green", "yellow"]
SIZES = list(range(1, 11))
MATERIALS = ["steel", "wood", "glass", "plastic"]
NAMES = ["Rohan", "Kiran", "Amitabh", "Sneha", "Vikram", "Priya", "Arjun",
         "Meera", "Kabir", "Ananya", "Rahul", "Divya", "Manoj", "Kavita",
         "Nikhil", "Pooja", "Sanjay", "Ritu", "Varun", "Shreya"]


def split_of(item_id):
    return "calib" if (zlib.crc32(item_id.encode()) % 10) < 6 else "test"


def describe(a):
    return (f"color={a['color']}, size={a['size']}, "
            f"material={a['material']}, fragile={a['fragile']}")


def rand_attrs():
    return {"color": rng.choice(COLORS), "size": rng.choice(SIZES),
            "material": rng.choice(MATERIALS), "fragile": rng.choice([True, False])}


# ------------------------------------------------------------------ constraint
def make_constraint(n):
    pool = [
        (lambda a: a["color"] == "red", "the option must be red"),
        (lambda a: a["color"] != "green", "the option must NOT be green"),
        (lambda a: a["color"] in ("blue", "yellow"), "the option must be blue or yellow"),
        (lambda a: a["size"] >= 5, "size must be at least 5"),
        (lambda a: a["size"] <= 6, "size must be at most 6"),
        (lambda a: a["size"] > 7, "size must be greater than 7"),
        (lambda a: a["size"] % 2 == 0, "size must be even"),
        (lambda a: a["size"] % 2 == 1, "size must be odd"),
        (lambda a: a["material"] in ("steel", "wood"), "material must be steel or wood"),
        (lambda a: a["material"] != "plastic", "material must NOT be plastic"),
        (lambda a: not a["fragile"], "the option must NOT be fragile"),
        (lambda a: a["fragile"], "the option must be fragile"),
    ]
    items, tries = [], 0
    while len(items) < n and tries < 20000:
        tries += 1
        rules = rng.sample(pool, rng.randint(2, 4))
        texts = [t for _, t in rules]
        if "the option must be fragile" in texts and "the option must NOT be fragile" in texts:
            continue
        opts = {k: rand_attrs() for k in ("A", "B", "C")}
        win = [k for k, v in opts.items() if all(p(v) for p, _ in rules)]
        if len(win) != 1:
            continue
        items.append({
            "id": f"v3-choice-constraint-{len(items)+1:03d}", "qtype": "choice",
            "subtype": "constraint",
            "instructions": "Pick the option that satisfies ALL of these rules: " + "; ".join(texts) + ".",
            "criteria": {k: f"Option {k}: {describe(v)}" for k, v in opts.items()},
            "label": win[0]})
    return items


# ------------------------------------------------------------------ arithmetic
def make_arithmetic(n):
    ops = [("+", lambda a, b: a + b), ("-", lambda a, b: a - b),
           ("*", lambda a, b: a * b)]
    items = []
    for i in range(n):
        kind = i % 3
        if kind == 0:      # expression comparison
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
            crit = {"A": e1, "B": e2}
        elif kind == 1:    # percentage of a number vs plain number
            base = rng.choice([80, 120, 150, 200, 240, 300, 400, 500])
            pct = rng.choice([10, 15, 20, 25, 30, 40, 50, 60, 75])
            val = base * pct / 100.0
            other = round(val * rng.choice([0.8, 0.9, 1.1, 1.25]), 2)
            if other == val:
                other = val + 5
            e1, e2 = f"{pct}% of {base}", f"{other:g}"
            label = "A" if val > other else "B"
            if rng.random() < 0.5:
                e1, e2, label = e2, e1, ("B" if label == "A" else "A")
            crit = {"A": e1, "B": e2}
        else:              # three-term sum vs product-ish comparison
            a, b, c = rng.randint(3, 40), rng.randint(3, 40), rng.randint(2, 12)
            v1 = a + b + c
            v2 = a * c
            if v1 == v2:
                v2 += 1
            e1, e2 = f"{a}+{b}+{c}", f"{a}x{c} (={v2} if computed, compare carefully)"
            e2 = f"{a}x{c}"
            label = "A" if v1 > v2 else "B"
            if rng.random() < 0.5:
                e1, e2, label = e2, e1, ("B" if label == "A" else "A")
            crit = {"A": e1, "B": e2}
        items.append({
            "id": f"v3-choice-arithmetic-{i+1:03d}", "qtype": "choice",
            "subtype": "arithmetic",
            "instructions": "Which expression has the larger value? Compute both exactly, then pick.",
            "criteria": crit, "label": label})
    return items


# --------------------------------------------------------------------- factual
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
    ("What is the capital of Canada?", ["Toronto", "Ottawa", "Vancouver"], 1),
    ("Which is the largest planet in our solar system?", ["Saturn", "Jupiter", "Neptune"], 1),
    ("What is the chemical symbol for gold?", ["Ag", "Fe", "Au"], 2),
    ("How many days are there in one week?", ["5", "7", "10"], 1),
    ("What is the capital of Italy?", ["Rome", "Venice", "Milan"], 0),
    ("What is the capital of Brazil?", ["Rio de Janeiro", "Sao Paulo", "Brasilia"], 2),
    ("Which planet is the hottest in our solar system?", ["Mercury", "Venus", "Mars"], 1),
    ("What is the square root of 144?", ["14", "12", "16"], 1),
    ("What is the capital of Egypt?", ["Cairo", "Alexandria", "Giza"], 0),
    ("Which gas do humans need to breathe to live?", ["Carbon dioxide", "Nitrogen", "Oxygen"], 2),
    ("What is the largest hot desert in the world?", ["Gobi", "Sahara", "Mojave"], 1),
    ("How many centimetres are in one metre?", ["10", "1000", "100"], 2),
    ("What is the capital of Russia?", ["Moscow", "Kiev", "Minsk"], 0),
    ("Which is the first month of the year?", ["December", "January", "February"], 1),
    ("Water freezes at 0 degrees on which temperature scale?", ["Fahrenheit", "Kelvin", "Celsius"], 2),
    ("What is the capital of China?", ["Shanghai", "Beijing", "Hong Kong"], 1),
    ("How many sides does a triangle have?", ["3", "4", "5"], 0),
    ("Which is the largest land animal?", ["Hippopotamus", "African elephant", "Giraffe"], 1),
    ("What is the currency of the United Kingdom?", ["Euro", "Dollar", "Pound sterling"], 2),
    ("What is the capital of Germany?", ["Munich", "Hamburg", "Berlin"], 2),
    ("What is 25 percent of 80?", ["20", "25", "30"], 0),
    ("Which planet is closest to the Sun?", ["Venus", "Mercury", "Earth"], 1),
    ("What is the capital of Spain?", ["Barcelona", "Madrid", "Seville"], 1),
    ("What is the main language of Brazil?", ["Spanish", "Portuguese", "French"], 1),
    ("How many hours are there in two days?", ["24", "36", "48"], 2),
    ("What is the chemical symbol for water?", ["CO2", "H2O", "O2"], 1),
    ("What is the capital of South Korea?", ["Busan", "Seoul", "Incheon"], 1),
    ("Which is the tallest land mammal?", ["Horse", "Elephant", "Giraffe"], 2),
    ("What is 9 multiplied by 8?", ["72", "81", "64"], 0),
    ("Which ocean lies on the east coast of India?", ["Bay of Bengal", "Arabian Sea", "Red Sea"], 0),
]


def make_factual():
    items = []
    for i, (q, opts, ai) in enumerate(FACTS):
        order = list(opts)
        rng.shuffle(order)
        keys = ["A", "B", "C"]
        items.append({
            "id": f"v3-choice-factual-{i+1:03d}", "qtype": "choice",
            "subtype": "factual",
            "instructions": q + " Pick the single correct answer.",
            "criteria": {k: v for k, v in zip(keys, order)},
            "label": keys[order.index(opts[ai])]})
    return items


# ----------------------------------------------------------------- achievement
def make_achievement(n):
    items, tries = [], 0
    while len(items) < n and tries < 20000:
        tries += 1
        k = 3 if items and len(items) % 3 == 0 else 2
        names = rng.sample(NAMES, k)
        rows = []
        ok = True
        for nm in names:
            t = round(rng.uniform(1.5, 6.0), 2)
            a = round(t * rng.uniform(0.55, 1.45), 2)
            rows.append((nm, t, a))
        pcts = [a / t * 100.0 for _, t, a in rows]
        srt = sorted(pcts, reverse=True)
        if len(srt) > 1 and srt[0] - srt[1] < 2.0:
            ok = False
        if not ok:
            continue
        order = list(range(k))
        rng.shuffle(order)
        keys = ["A", "B", "C"][:k]
        criteria = {keys[j]: (f"representative {rows[order[j]][0]}: target units {rows[order[j]][1]:.2f}k, "
                              f"achieved units {rows[order[j]][2]:.2f}k") for j in range(k)}
        best = max(range(k), key=lambda m: rows[m][2] / rows[m][1])
        items.append({
            "id": f"v3-choice-achieve-{len(items)+1:03d}", "qtype": "choice",
            "subtype": "achievement",
            "instructions": ("Achievement % = achieved / target x 100. Which representative has the "
                             "HIGHEST achievement percentage? Compute each exactly, then pick."),
            "criteria": criteria, "label": keys[order.index(best)]})
    return items


# --------------------------------------------------------------------- ranking
def make_ranking(n):
    items = []
    for i in range(n):
        k = 5 if i % 4 == 0 else 4
        names = rng.sample(NAMES, k)
        vals = [round(rng.uniform(0.4, 9.0), 2) for _ in range(k)]
        while len(set(vals)) != k:
            vals = [round(v + 0.13, 2) for v in vals]
        keys = ["A", "B", "C", "D", "E"][:k]
        order = list(range(k))
        rng.shuffle(order)
        criteria = {keys[j]: f"Beat of {names[order[j]]}: sales units {vals[order[j]]:.2f}k"
                    for j in range(k)}
        best = max(range(k), key=lambda m: vals[m])
        items.append({
            "id": f"v3-choice-ranking-{i+1:03d}", "qtype": "choice",
            "subtype": "ranking",
            "instructions": "Which beat has the HIGHEST sales? Compare the values exactly, then pick.",
            "criteria": criteria, "label": keys[order.index(best)]})
    return items


# ------------------------------------------------------------------------ slab
def make_slab(n):
    """Stated slab rule + one representative's numbers; exactly one statement true."""
    bands = [(110.0, "Excellent"), (100.0, "Good"), (90.0, "Average"), (0.0, "Poor")]
    def band_of(p):
        for lo, name in bands:
            if p >= lo:
                return name
    items, tries = [], 0
    while len(items) < n and tries < 20000:
        tries += 1
        nm = rng.choice(NAMES)
        t = round(rng.uniform(1.5, 6.0), 2)
        p = rng.uniform(0.6, 1.35)
        a = round(t * p, 2)
        pct = a / t * 100.0
        band = band_of(pct)
        others = [b for _, b in bands if b != band]
        rng.shuffle(others)
        stmts = [f"{nm}'s rating is '{band}'",
                 f"{nm}'s rating is '{others[0]}'",
                 f"{nm}'s rating is '{others[1]}'"]
        order = [0, 1, 2]
        rng.shuffle(order)
        keys = ["A", "B", "C"]
        criteria = {keys[j]: stmts[order[j]] for j in range(3)}
        items.append({
            "id": f"v3-choice-slab-{len(items)+1:03d}", "qtype": "choice",
            "subtype": "slab",
            "instructions": (
                "Rating slabs by achievement % (achieved/target x 100): 110% or above = "
                "'Excellent'; 100-109.99% = 'Good'; 90-99.99% = 'Average'; below 90% = 'Poor'. "
                f"representative {nm}: target units {t:.2f}k, achieved units {a:.2f}k. "
                "Compute the achievement % exactly. Which statement is TRUE?"),
            "criteria": criteria, "label": keys[order.index(0)]})
    return items


# ----------------------------------------------------------------------- manday
def make_manday(n):
    """Manday rule: visited >= 70% of scheduled. Exactly one of three earned it."""
    items, tries = [], 0
    while len(items) < n and tries < 20000:
        tries += 1
        names = rng.sample(NAMES, 3)
        rows, earned = [], []
        for j, nm in enumerate(names):
            sched = rng.choice([20, 24, 25, 30, 40])
            if j == 0:
                vis = int(sched * rng.uniform(0.72, 0.98))
            else:
                vis = int(sched * rng.uniform(0.30, 0.66))
            rows.append((nm, vis, sched))
            earned.append(vis / sched >= 0.70)
        if sum(earned) != 1:
            continue
        order = [0, 1, 2]
        rng.shuffle(order)
        keys = ["A", "B", "C"]
        criteria = {keys[j]: (f"{rows[order[j]][0]}: visited {rows[order[j]][1]} of "
                              f"{rows[order[j]][2]} scheduled outlets") for j in range(3)}
        winner = earned.index(True)
        items.append({
            "id": f"v3-choice-manday-{len(items)+1:03d}", "qtype": "choice",
            "subtype": "manday",
            "instructions": (
                "Manday rule: a representative earns the manday only if outlets visited are at "
                "least 70% of outlets scheduled. Compute each percentage exactly. "
                "Which representative earned the manday?"),
            "criteria": criteria, "label": keys[order.index(winner)]})
    return items


# ------------------------------------------------------------------------- ties
def make_ties(n):
    items = []
    for i in range(n):
        attrs = {"color": "red", "size": 6, "material": "steel", "fragile": False}
        items.append({
            "id": f"v3-choice-tie-{i+1:03d}", "qtype": "choice", "subtype": "tie",
            "instructions": ("Pick the option that satisfies ALL of these rules: the option must "
                             "be red; size must be at least 5; material must be steel or wood; "
                             "the option must NOT be fragile."),
            "criteria": {"A": f"Option A: {describe(attrs)}",
                         "B": f"Option B: {describe(attrs)}"},
            "label": "TIE"})
    return items


# ------------------------------------------------------------------ score/count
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
                cand = rand_attrs()
                v = sum(1 for r, _ in rules if not r(cand))
                if v == target_viol:
                    attrs, viol = cand, v
                    break
            if attrs is None:
                continue
            items.append({
                "id": f"v3-score-count-{i+1:03d}-{key}", "qtype": "score",
                "subtype": "count",
                "instructions": (f"Rate this option 1-5 by counting how many of these rules it "
                                 f"violates: {'; '.join(texts)}. {mapping} Option: {describe(attrs)}."),
                "criteria": ["1", "2", "3", "4", "5"],
                "label": {0: "5", 1: "4", 2: "3"}.get(viol, "2")})
    return items


# -------------------------------------------------------------------- score/kpi
def make_score_kpi(n):
    rubrics = [
        ("scan coverage", "assets scanned", "equipment units in total",
         [(95, "5"), (85, "4"), (70, "3"), (50, "2")]),
        ("attendance", "days present", "working days in the month",
         [(95, "5"), (85, "4"), (70, "3"), (50, "2")]),
        ("site visit coverage", "outlets visited", "outlets scheduled",
         [(95, "5"), (85, "4"), (70, "3"), (50, "2")]),
    ]
    items = []
    for i in range(n):
        name, num_word, den_word, bands = rubrics[i % len(rubrics)]
        total = rng.choice([10, 12, 15, 20, 25, 30, 40])
        done = rng.randint(0, total)
        cov = done / total * 100.0
        label = "1"
        for lo, lab in bands:
            if cov >= lo:
                label = lab
                break
        band_txt = "; ".join(f"{lo}% or above -> {lab}" for lo, lab in bands)
        items.append({
            "id": f"v3-score-kpi-{i+1:03d}", "qtype": "score", "subtype": "kpi",
            "instructions": (
                f"Rate this {name} from 1 to 5 using ONLY this rubric: {band_txt}; "
                f"below 50% -> 1. Data: {done} {num_word} out of {total} {den_word}. "
                "Compute the percentage exactly, then rate."),
            "criteria": ["1", "2", "3", "4", "5"], "label": label})
    return items


# ----------------------------------------------------------------- score/rubric
def make_score_rubric(n):
    """Composite stated rubric: component points summed, clamped to 1..5."""
    items = []
    for i in range(n):
        total_assets = rng.choice([10, 12, 20])
        scanned = rng.randint(0, total_assets)
        cov = scanned / total_assets * 100.0
        cov_pts = 3 if cov >= 90 else 2 if cov >= 70 else 1 if cov >= 50 else 0
        sched = rng.choice([20, 25, 30])
        visited = rng.randint(0, sched)
        att = visited / sched * 100.0
        att_pts = 2 if att >= 95 else 1 if att >= 80 else 0
        score = max(1, min(5, cov_pts + att_pts))
        items.append({
            "id": f"v3-score-rubric-{i+1:03d}", "qtype": "score", "subtype": "rubric",
            "instructions": (
                "Compute the final score 1-5 using ONLY this rubric. Coverage points: "
                "scan coverage >= 90% -> 3 points; 70-89.99% -> 2; 50-69.99% -> 1; "
                "below 50% -> 0. Attendance points: visited >= 95% of scheduled -> 2; "
                "80-94.99% -> 1; below 80% -> 0. Final score = coverage points + "
                "attendance points, minimum 1, maximum 5. "
                f"Data: scanned {scanned} of {total_assets} assets; visited {visited} of "
                f"{sched} scheduled outlets. Compute both percentages exactly, then score."),
            "criteria": ["1", "2", "3", "4", "5"], "label": str(score)})
    return items


def main():
    items = []
    items += make_constraint(110)
    items += make_arithmetic(130)
    items += make_factual()            # 50
    items += make_achievement(130)
    items += make_ranking(100)
    items += make_slab(70)
    items += make_manday(50)
    items += make_ties(30)
    items += make_score_count(50)      # 150
    items += make_score_kpi(100)
    items += make_score_rubric(80)
    for it in items:
        it["split"] = split_of(it["id"])
        if it["qtype"] == "choice" and it["label"] != "TIE":
            assert it["label"] in it["criteria"], it["id"]
        if it["qtype"] == "score":
            assert it["label"] in it["criteria"], it["id"]
    assert len(items) == 1000, f"expected 1000 items, got {len(items)}"
    with open(OUT, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    from collections import Counter
    print(f"wrote {len(items)} items -> {OUT}")
    print("by subtype:", Counter(it["subtype"] for it in items))
    print("by split:", Counter((it["qtype"], it["split"]) for it in items))


if __name__ == "__main__":
    main()
