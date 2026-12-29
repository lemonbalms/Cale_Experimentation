"""Is the effective output where an option becomes distinguishable?"""

import random

from experiments.cale import causal_place as p
from experiments.cale import lab_plan
from experiments.cale.causal_stats import check

NAME = "unique-30"
SEED = 280070
weight = p.weight
FORMS = ("first", "middle", "last", "all")
ARMS = p.ARMS

RULES = p.RULES | {
    "seed": SEED,
    "forms": list(FORMS),
    "design": "48 new four-number lists, two languages and two right-count ranks. Keep three digits per number, all option locations and rank answers fixed within list. Distinctive digit in first, middle or last position only; fourth format all three positions distinctive. Same K15 transfer, two output heads, matched groups and controls as place-29. Freeze before examining place-29 scores.",
    "criteria": "Repeat all per-format place-29 endpoint and signed interaction gates across both languages. For first-only and middle-only distinctive formats also test a prespecified rival in which the distinctive digit beats final and the other preceding position, beats noncandidate at same position, and raw candidate and all-digit effects are positive. Same pooled lower bound, per rank/template and baseline criteria. Do not infer a universal effect from pooled format means.",
}


def rows():
    raw = p.fresh(SEED, p.SEED)
    rng = random.Random(SEED)
    data = []
    assigned = {}
    used = {tuple(sorted(r["options"])) for r in p.rows()}
    for i in range(0, len(raw), 2):
        r = raw[i]
        n = r["block"]
        if n not in assigned:
            while True:
                cols = [rng.sample("123456789", 4) for _ in range(3)]
                constants = [
                    rng.choice([s for s in "123456789" if s not in c]) for c in cols
                ]
                mapping = {}
                for f, form in enumerate(FORMS):
                    values = [
                        "".join(
                            cols[j][k] if j == f or f == 3 else constants[j]
                            for j in range(3)
                        )
                        for k in range(4)
                    ]
                    mapping[form] = dict(zip(map(str, r["list"]), values, strict=True))
                keys = {tuple(sorted(z.values())) for z in mapping.values()}
                if len(keys) == 4 and not used & keys:
                    break
            assigned[n] = mapping
            used.update(keys)
        for form in FORMS:
            lookup = assigned[n][form]
            seq = [lookup[str(x)] for x in r["list"]]
            opts = [lookup[x] for x in r["options"]]
            for item in raw[i : i + 2]:
                row = p.make(item, form, seq, opts)
                row["id"] = "unique-" + row["id"]
                data.append(row)
    check(len(assigned) == 48, "missing lists")
    return p.validate(data, FORMS)


def contract():
    return RULES | {
        "rows": p.prior.natural.digest(rows()),
        "positions": lab_plan.digest(FORMS),
    }
