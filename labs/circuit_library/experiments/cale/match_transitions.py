"""Descriptive paired reversals and restoration on the exact same rows.

Defined after inspecting the aggregate 206 outcomes. Never changes the original
or secondary decision. All counts are rows of 96 lists, not independent trials.
"""

import json
from collections import Counter

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import match_data as data
from experiments.cale import match_plan as p
from experiments.cale import match_report as report
from experiments.cale.causal_stats import check
from experiments.cale.tandem_report import WIN

OUTCOMES = ("neither", "blocked_only", "kept_only", "both")


def masks(wins, y):
    """A reversal starts with a correct native winner and ends at its unique rival."""
    check(all(v.shape == y.shape for v in wins.values()), "shape mismatch")
    original = wins["base"] == y
    alt = y ^ 1
    switched = original & (wins["edit"] == alt)
    block = wins["block"] == y
    keep = wins["keep"] == alt
    return {
        "original": original,
        "switched": switched,
        "restored": switched & block,
        "retained": switched & keep,
        "neither": switched & ~block & ~keep,
        "blocked_only": switched & block & ~keep,
        "kept_only": switched & ~block & keep,
        "both": switched & block & keep,
    }


def tally(events):
    counts = {k: int(v.sum()) for k, v in events.items()}
    check(
        sum(counts[k] for k in OUTCOMES) == counts["switched"]
        and counts["restored"] == counts["both"] + counts["blocked_only"]
        and counts["retained"] == counts["both"] + counts["kept_only"],
        "transition partition",
    )
    return counts


def record(events):
    check(
        all(v.dtype == bool and v.shape == (96, 2, 16) for v in events.values()),
        "expected 32 rows per list",
    )
    per_list = events["both"].sum((1, 2))
    return tally(events) | {
        "front": tally({k: v[:, 0] for k, v in events.items()}),
        "back": tally({k: v[:, 1] for k, v in events.items()}),
        "both_histogram": {
            str(int(k)): int(n) for k, n in sorted(Counter(per_list).items())
        },
        "per_list": {k: v.sum((1, 2)).tolist() for k, v in events.items()},
    }


def compare(letters, pairs):
    """XOR1 changes the target. XOR3 keeps it. Their label positions change identically."""
    out = {}
    check(np.array_equal(letters["original"], pairs["original"]), "different receivers")
    for name in ("switched", "both"):
        a = letters[name]
        b = pairs[name]
        out[name] = {
            "letter_only": int((a & ~b).sum()),
            "pair_only": int((b & ~a).sum()),
            "either_donor": int((a | b).sum()),
            "both_donors": int((a & b).sum()),
            "neither_correct_start": int((letters["original"] & ~a & ~b).sum()),
        }
    return out


def transitions(x, y, layout):
    wins = {"base": WIN(x["base"])}
    wins.update(
        {arm: WIN(x[data.key(layout, arm)]) for arm in ("edit", "block", "keep")}
    )
    return masks(wins, y)


def cohort(group, baseline, primary):
    summary = {layout: {} for layout in p.LAYOUTS}
    saved = {layout: {} for layout in p.LAYOUTS}
    for mode in p.MODES:
        x, labels, refs = data.gather(group, mode, baseline)
        check(refs == primary["inputs"][mode], "trial drift")
        for layout in p.LAYOUTS:
            events = transitions(x, labels[0], layout)
            row = record(events)
            old = primary["layouts"][layout]["modes"][mode]["arms"]
            check(
                row["original"] == old["base"]["truth"]
                and row["switched"] == old["edit"]["base_to_rival"],
                "transition mismatch",
            )
            summary[layout][mode] = row
            if mode in ("letter-tag", "pair-tag"):
                saved[layout][mode] = events
    return {
        "layouts": summary,
        "same_receiver": {
            k: compare(v["letter-tag"], v["pair-tag"]) for k, v in saved.items()
        },
    }


def build():
    primary = preflight.read(p.ROOT / "match-audit.json")
    native = report.verified()
    check(
        primary["native"] == lab_plan.digest(native)
        and primary["rules"] == lab_plan.digest(p.RULES),
        "audit metadata",
    )
    return {
        "primary": lab_plan.digest(primary),
        "scope": "descriptive after inspecting 206",
        "groups": {g: cohort(g, native[g], primary["groups"][g]) for g in p.COHORTS},
    }


if __name__ == "__main__":
    print(json.dumps(build(), allow_nan=False, separators=(",", ":")))
