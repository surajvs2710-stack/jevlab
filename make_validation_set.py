#!/usr/bin/env python3
"""Build a labelled validation set for the local JEV decision backends.

Every item has a *computed* ground-truth label — no human judgement, no
estimates. The set tests what the decision models are actually for:
rule application, constraint satisfaction, and knowing when to abstain.

Item types
----------
choice/constraint : instructions list hard rules; options carry attributes;
                    exactly one option satisfies every rule. Label = that key.
choice/arithmetic : "which expression is larger" — label computed exactly.
choice/factual    : stable, well-known facts with one correct option.
score/count       : instructions give an explicit violations->score mapping;
                    each option is scored; label computed from violations.
choice/tie        : two options satisfy the rules identically. Label = "TIE";
                    correct behaviour is ~0.5 confidence (tests overconfidence).

Output: validation_set.jsonl — one JSON object per line:
  {id, qtype, subtype, instructions, criteria, label, state_note}

Deterministic: fixed seed, so the set is reproducible and auditable.
"""
import json
import os
import random

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation_set.jsonl")
rng = random.Random(20260930)

COLORS = ["red", "blue", "green", "yellow"]
SIZES = list(range(1, 11))
MATERIALS = ["steel", "wood", "glass", "plastic"]
FRAGILE = [True, False]


def describe(attrs):
    return (
        f"color={attrs['color']}, size={attrs['size']}, "
        f"material={attrs['material']}, fragile={attrs['fragile']}"
    )


def satisfies(attrs, rules):
    return all(pred(attrs) for pred, _ in rules)


def rule_texts(rules):
    return [t for _, t in rules]


def make_constraint_items(n):
    items = []
    rule_pool = [
        (lambda a: a["color"] == "red", "the option must be red"),
        (lambda a: a["color"] != "green", "the option must NOT be green"),
        (lambda a: a["size"] >= 5, "size must be at least 5"),
        (lambda a: a["size"] <= 6, "size must be at most 6"),
        (lambda a: a["size"] % 2 == 0, "size must be even"),
        (lambda a: a["material"] in ("steel", "wood"), "material must be steel or wood"),
        (lambda a: not a["fragile"], "the option must NOT be fragile"),
        (lambda a: a["fragile"], "the option must be fragile"),
    ]
    i = 0
    while len(items) < n:
        i += 1
        k = rng.randint(2, 3)
        rules = rng.sample(rule_pool, k)
        # skip contradictory rule pairs (fragile vs not fragile)
        texts = rule_texts(rules)
        if "the option must be fragile" in texts and "the option must NOT be fragile" in texts:
            continue
        opts = {}
        for key in ("A", "B", "C"):
            opts[key] = {
                "color": rng.choice(COLORS),
                "size": rng.choice(SIZES),
                "material": rng.choice(MATERIALS),
                "fragile": rng.choice(FRAGILE),
            }
        winners = [k2 for k2, v in opts.items() if satisfies(v, rules)]
        if len(winners) != 1:  # need exactly one correct answer
            continue
        instructions = (
            "Pick the option that satisfies ALL of these rules: "
            + "; ".join(texts) + "."
        )
        criteria = {k2: f"Option {k2}: {describe(v)}" for k2, v in opts.items()}
        items.append({
            "id": f"choice-constraint-{len(items)+1:03d}",
            "qtype": "choice", "subtype": "constraint",
            "instructions": instructions, "criteria": criteria,
            "label": winners[0],
        })
    return items


def make_arithmetic_items(n):
    items = []
    ops = [
        ("+", lambda a, b: a + b), ("-", lambda a, b: a - b),
        ("*", lambda a, b: a * b),
    ]
    for i in range(n):
        while True:
            a, b = rng.randint(2, 49), rng.randint(2, 49)
            c, d = rng.randint(2, 49), rng.randint(2, 49)
            (op1, f1), (op2, f2) = rng.sample(ops, 2)
            v1, v2 = f1(a, b), f2(c, d)
            if v1 != v2 and v1 > 0 and v2 > 0:
                break
        e1, e2 = f"{a}{op1}{b}", f"{c}{op2}{d}"
        label = "A" if v1 > v2 else "B"
        if rng.random() < 0.5:  # randomise which side is larger
            e1, e2, label = e2, e1, ("B" if label == "A" else "A")
        items.append({
            "id": f"choice-arithmetic-{i+1:03d}",
            "qtype": "choice", "subtype": "arithmetic",
            "instructions": "Which arithmetic expression has the larger value? "
                            "Compute both exactly, then pick.",
            "criteria": {"A": e1, "B": e2},
            "label": label,
        })
    return items


FACTS = [
    ("What is the capital of France?", {"A": "Paris", "B": "Lyon", "C": "Marseille"}, "A"),
    ("What is the capital of Japan?", {"A": "Osaka", "B": "Tokyo", "C": "Kyoto"}, "B"),
    ("How many days are in a leap year?", {"A": "365", "B": "366", "C": "364"}, "B"),
    ("Which planet is known as the Red Planet?", {"A": "Venus", "B": "Jupiter", "C": "Mars"}, "C"),
    ("What is H2O commonly known as?", {"A": "Water", "B": "Hydrogen", "C": "Salt"}, "A"),
    ("How many continents are there on Earth?", {"A": "5", "B": "6", "C": "7"}, "C"),
    ("Which is the largest ocean?", {"A": "Atlantic", "B": "Pacific", "C": "Indian"}, "B"),
    ("What does CPU stand for?", {"A": "Central Processing Unit", "B": "Computer Personal Unit", "C": "Central Program Utility"}, "A"),
    ("Which gas do plants absorb for photosynthesis?", {"A": "Oxygen", "B": "Carbon dioxide", "C": "Nitrogen"}, "B"),
    ("How many minutes are in one hour?", {"A": "100", "B": "60", "C": "90"}, "B"),
]


def make_factual_items():
    items = []
    for i, (q, opts, label) in enumerate(FACTS):
        order = list(opts.items())
        rng.shuffle(order)
        criteria = {chr(65 + j): v for j, (_, v) in enumerate(order)}
        new_label = [k for k, (_, v) in zip(criteria, order) if v == opts[label]][0]
        items.append({
            "id": f"choice-factual-{i+1:03d}",
            "qtype": "choice", "subtype": "factual",
            "instructions": q + " Pick the single correct answer.",
            "criteria": criteria,
            "label": new_label,
        })
    return items


def make_score_items(n):
    """Options violate 0..3 listed rules; instructions map violations->score."""
    items = []
    mapping = "Score mapping (violations -> score): 0->5, 1->4, 2->3, 3->2, 4 or more->1."
    rule_pool = [
        (lambda a: a["color"] == "blue", "must be blue"),
        (lambda a: a["size"] >= 4, "size at least 4"),
        (lambda a: a["material"] != "glass", "must not be glass"),
        (lambda a: not a["fragile"], "must not be fragile"),
    ]
    for i in range(n):
        rules = rng.sample(rule_pool, 3)
        texts = rule_texts(rules)
        for opt_idx, key in enumerate(("A", "B", "C")):
            # engineer a spread of violation counts across options
            target_viol = [0, 1, 2][opt_idx] if i % 2 == 0 else [2, 0, 1][opt_idx]
            for _ in range(200):  # find attrs with exactly target_viol violations
                attrs = {
                    "color": rng.choice(COLORS), "size": rng.choice(SIZES),
                    "material": rng.choice(MATERIALS), "fragile": rng.choice(FRAGILE),
                }
                viol = sum(1 for r, _ in rules if not r(attrs))
                if viol == target_viol:
                    break
            score = {0: "5", 1: "4", 2: "3"}.get(viol, "2")
            items.append({
                "id": f"score-count-{i+1:03d}-{key}",
                "qtype": "score", "subtype": "count",
                "instructions": (
                    f"Rate this option 1-5 by counting how many of these rules it "
                    f"violates: {'; '.join(texts)}. {mapping} "
                    f"Option: {describe(attrs)}."
                ),
                "criteria": ["1", "2", "3", "4", "5"],
                "label": score,
            })
    return items


def make_tie_items(n):
    items = []
    for i in range(n):
        attrs = {
            "color": "red", "size": 6, "material": "steel", "fragile": False,
        }
        instructions = (
            "Pick the option that satisfies ALL of these rules: the option must "
            "be red; size must be at least 5; material must be steel or wood; "
            "the option must NOT be fragile."
        )
        criteria = {
            "A": f"Option A: {describe(attrs)}",
            "B": f"Option B: {describe(attrs)}",
        }
        items.append({
            "id": f"choice-tie-{i+1:03d}",
            "qtype": "choice", "subtype": "tie",
            "instructions": instructions, "criteria": criteria,
            "label": "TIE",  # no correct pick; honest answer ~= 0.5 confidence
        })
    return items


def main():
    items = []
    items += make_constraint_items(10)
    items += make_arithmetic_items(10)
    items += make_factual_items()
    items += make_score_items(20)
    items += make_tie_items(10)
    # sanity: labels always valid
    for it in items:
        if it["qtype"] == "choice" and it["label"] != "TIE":
            assert it["label"] in it["criteria"], it["id"]
        if it["qtype"] == "score":
            assert it["label"] in it["criteria"], it["id"]
    with open(OUT, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    print(f"wrote {len(items)} items -> {OUT}")


if __name__ == "__main__":
    main()
