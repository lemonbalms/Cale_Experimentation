"""Recompute offset tests from public per-letter energy sums and immutable hashes."""

import itertools
import json
import math

from experiments.cale import crossing_center as c
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

ERRORS = ("raw", "centered", "reverse")
TARGETS = ("contrast", "empirical")


def pool(records):
    records = list(records)
    total = sum(r["expected_sq"] for r in records)
    offset = sum(r["offset_sq"] for r in records)
    check(total > 0 and offset > 0, "scale")
    return {
        "offset": math.sqrt(offset / total),
        "cosine": sum(r["dot"] for r in records) / math.sqrt(offset * total),
        **{
            k: math.sqrt(sum(r["residual_sq"][k] for r in records) / total)
            for k in ERRORS
        },
    }


def validate(group, rows):
    check(set(rows) == set(c.p.ABC), "letters")
    for obj in rows.values():
        check(set(obj) == set(TARGETS), "reference")
        for r in obj.values():
            a = r["residual_sq"]
            check(
                set(a) == set(ERRORS)
                and min(a.values()) >= 0
                and r["expected_sq"] > 0
                and r["offset_sq"] > 0
                and all(
                    math.isfinite(x)
                    for x in [r["dot"], r["expected_sq"], r["offset_sq"], *a.values()]
                ),
                "energies",
            )
            check(
                math.isclose(
                    a["centered"] + a["reverse"],
                    2 * (a["raw"] + r["offset_sq"]),
                    rel_tol=1e-9,
                ),
                "parallelogram",
            )
    for target in TARGETS:
        items = [v[target] for v in rows.values()]
        s = pool(items)
        check(
            abs(s["cosine"]) < 1e-9 and len({r["offset_sq"] for r in items}) == 1,
            "balanced offset",
        )
        if group == "237":
            check(
                math.isclose(
                    s["centered"] ** 2 + s["offset"] ** 2, s["raw"] ** 2, rel_tol=1e-9
                ),
                "fit identity",
            )


def main(root):
    raw = preflight.read(root / "crossing-offsets.json")
    check(
        raw["rules"] == lab_plan.digest(c.RULES) and raw["hashes"] == c.verify(root),
        "measurement inputs",
    )
    sites = raw["sites"]
    check(set(sites) == set(map(str, c.p.old.SITES)), "layers")
    tags = [a + "." + b for a, b in itertools.product(c.p.MAPS, c.p.EDITS)]
    for layer in sites.values():
        check(set(layer) == set(tags), "conditions")
        for trial in layer.values():
            check(
                len(bytes.fromhex(trial["signature"])) == 32
                and set(trial["panels"]) == {"237", "238"},
                "panels",
            )
            for g, q in trial["panels"].items():
                validate(g, q)

    def summary(layers, g, letters=c.p.ABC):
        return {
            tag: {
                target: pool(
                    site[tag]["panels"][g][a][target]
                    for site in layers
                    for a in letters
                )
                for target in TARGETS
            }
            for tag in tags
        }

    panels = {}
    for group in ("237", "238"):
        joint = summary(sites.values(), group)
        selected = [joint[word + ".write"]["contrast"] for word in c.p.MAPS]
        panels[group] = {
            "pass": all(r["centered"] < min(r["raw"], r["reverse"]) for r in selected),
            "pooled": joint,
            "by_letter": {a: summary(sites.values(), group, a) for a in c.p.ABC},
            "by_layer": {i: summary([layer], group) for i, layer in sites.items()},
        }
    return {
        "source": lab_plan.digest(raw),
        "panels": panels,
        "explore": all(r["pass"] for r in panels.values()),
    }


if __name__ == "__main__":
    print(json.dumps(main(c.p.ROOT), allow_nan=False, indent=2))
