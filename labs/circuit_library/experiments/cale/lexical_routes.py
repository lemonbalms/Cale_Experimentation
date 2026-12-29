"""Describe joint outcomes on the same examples, retaining failures and alternative choices."""

import json
from collections import Counter

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import lexical_report as weight
from experiments.cale import recombine_plan as p
from experiments.cale.causal_stats import check
from experiments.cale.tandem_report import WIN


def classify(z, y):
    base, token, block, keep = [WIN(z[k]) for k in ("base", "token", "block", "keep")]
    check(
        all(x.shape == y.shape for x in (base, token, block, keep)), "mismatched rows"
    )
    changed = (base == y) & (token == (y ^ 1))
    original = block == y
    transferred = keep == (y ^ 1)
    cases = np.full(y.shape, "outside", dtype=object)
    for name, mask in {
        "both": original & transferred,
        "block_only": original & ~transferred,
        "keep_only": ~original & transferred,
        "neither": ~original & ~transferred,
    }.items():
        cases[changed & mask] = name
    return cases


def summarize(cases, slots, y):
    check(cases.shape == slots.shape == y.shape, "layout")

    def count(mask):
        values = Counter(cases[mask])
        return {
            k: values[k]
            for k in ("both", "block_only", "keep_only", "neither", "outside")
        }

    table = {}
    for slot in range(4):
        for old in (slot, slot ^ 1):
            mask = (slots == slot) & (y == old)
            check(mask.sum() == 384, "first-order balance")
            table[f"{slot + 1}.{'ABCD'[old]}"] = count(mask)
    return {"all": count(np.ones_like(slots, dtype=bool)), "by_slot_and_letter": table}


def build():
    ref = preflight.read(p.ROOT / "lexical-report.json")
    stamp = weight.certificate()
    check(stamp == ref["replay"], "changed replay")
    result = {}
    for group, seeds in p.COHORTS.items():
        z, gold, refs = weight.prepare(group, stamp)
        y = gold["original"]
        slots = np.array(
            [r["slot"] for seed in seeds for r in p.generate(seed)]
        ).reshape(y.shape)
        out = summarize(classify(z, y), slots, y)
        expected = ref["groups"][group]
        check(
            refs == expected["sources"]
            and out["all"]["both"] == expected["block_and_keep"]
            and y.size - out["all"]["outside"] == expected["original_to_swapped"],
            "reference mismatch",
        )
        result[group] = out
    return {
        "primary": lab_plan.digest(ref),
        "scope": "Descriptive after the primary analysis. Slot numbers are one-based. Outside includes every row without a correct original followed by the expected reversal.",
        "groups": result,
    }


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, allow_nan=False))
