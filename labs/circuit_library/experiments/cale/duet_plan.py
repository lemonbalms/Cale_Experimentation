"""Two disjoint replications of the interaction between two U-to-suffix crossings."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import duet_route as route
from experiments.cale import (
    lab_plan,
    preflight,
    recombine_plan,
    region_audit,
    spacing_inputs,
)
from experiments.cale import limb_plan as old
from experiments.cale.causal_stats import check

ROOT = route.ROOT
PROBE = "d3c0f40e99a81264f85b5ea1a863b897bef02d42410d4df79c04d21609d363ca"
COHORTS = {"232": (280446, 280449), "233": (280450, 280455)}
SEEDS = {
    s: f"duet-{g}{x}"
    for g, ss in COHORTS.items()
    for s, x in zip(ss, "ab", strict=True)
}
PAIRS = old.PAIRS
INPUTS = old.INPUTS
PREFIXES = old.PREFIXES
TARGET = (27, 31)
COMPARATORS = {"later": (35, 39), "before": (26, 30), "after": (28, 32)}
BASE = {"l": route.LOW, "u1": route.HIGH}


def schedules(main):
    d = BASE.copy()
    for mode, on, off in (("pass", "1", "0"), ("cut", "0", "1")):
        for k, sites in {"27": (27,), "31": (31,), "pair": TARGET}.items():
            d[f"{mode}.{k}"] = route.select(sites, on, off)
        if main:
            for k, sites in COMPARATORS.items():
                d[f"{mode}.{k}"] = route.select(sites, on, off)
            for i, tag in ((35, "35"), (39, "39")):
                d[f"{mode}.{tag}"] = route.select([i], on, off)
            for k, char in zip(
                ("wrong", "rot0", "rot1"),
                ("wab" if mode == "pass" else "WAB"),
                strict=True,
            ):
                d[f"{mode}.{k}"] = route.select(TARGET, char, off)
    return d


PRIMARY = schedules(True)
SECOND = schedules(False)
UNDO = ("undo.l", "undo.u1")
ARMS = (*INPUTS, *PRIMARY, *UNDO, *(f"second.{k}" for k in (*SECOND, *UNDO)))
RULES = {
    "probe": PROBE,
    "calibration": lab_plan.digest(old.previous.inputs()),
    "sample": "First four admissible 48-list seeds after 280444. Exclude the 10,704 earlier sorted lists and duplicates. Six ascending pairs with 16 per cohort, fixed Korean frame, 94 tokens, fixed grid, single prompts. Use all lists. Second slot is a separate descriptive check, not a replication.",
    "original": "Same native eligibility as 228/229. All four native score vectors must replay exactly, all shared prefixes identical at every layer. Four positive 24-list means and positive adjusted lower bound, >=72/96 correct per arm and >=64/96 jointly correct per prespecified prefix pair.",
    "source": "From output 23 exchange both label states, then at output 24 vary just incoming R at U with the 224 frozen letter step. Before each layer 25-39 supply U from L (0) or from R-only (1). Preserve the suffix at every step. Restore both endpoints through every layer. Run two slots.",
    "controls": "At each of 27 and 31 apply two fixed permutations preserving change length relative to each background, norm error <=1e-9, absolute cosine <0.95. Wrong source starts at 24 with R from same first letter to the wrong end. At gate normalize its difference from each receiver to the real step, require relative length error <=2% after rounding. Compare neighboring pairs and 35+39. A failed control fails full specificity.",
    "site": "Require L selects old, R-only selects new. Joint pass must select new and beat L for new. Joint cut must select old and beat R-only for old. For full selectivity require joint pass and cut beat their respective controls in the target direction.",
    "replacement": "Test rescue by each member with its partner shut. Both pass.27 and pass.31 must beat L for new. Both cut.27 and cut.31 must beat cut.pair for new. Require full selectivity plus positive adjusted lower bound and all strata positive for strict same-list incidence minus 0.10. Strict means L and cut.pair old and all of u1, pass.pair, pass.27, pass.31, cut.27, cut.31 new. This detects a replicating subset. No global equivalence or unique pathway is assumed.",
    "interaction": "For both other crossings closed and open compute I=gap11-gap10-gap01+gap00 with gap=new logit minus old logit. Test negative separately on each background, and positive independently. Numerical interaction does not gate behavioral substitution. Also report signed choices and margins by path, joint-only and bypass cases, and per-letter patterns.",
    "statistics": "Within each cohort use spacing_data.tests, 100000 paired stratified bootstrap draws, lower quantile 0.025/2048, four positive 24-list means. Require signed unique win (+1 else -1) and margin over best competitor except interaction and incidence. Both cohorts required separately. No tuning or pooling.",
    "primary": PRIMARY,
    "second": SECOND,
    "arms": ARMS,
    "prefixes": PREFIXES,
    "seeds": SEEDS,
}


def history():
    seen = old.history()
    for s in SEEDS:
        region_audit.include(seen, recombine_plan.layout_rows(s))
    check(len(seen) == 10896, "history")
    return seen


def generate(seed):
    check(seed in SEEDS, "panel")
    source = recombine_plan.layout_rows(seed)
    rows = []
    for k in range(48):
        first = PAIRS[k % 6]
        other = "".join(x for x in "ABCD" if x not in first)
        order = first + (other[::-1] if (k // 6) % 2 else other)
        for j in range(4):
            rows.append(
                spacing_inputs.frame(
                    source,
                    k,
                    k,
                    (k // 12) % 2,
                    j // 2,
                    order,
                    j % 2,
                    -1,
                    f"duet-{seed}-{k}-{j}",
                )
            )
    return rows


def contract(seed, rows, info):
    return {
        "seed": seed,
        "rows": lab_plan.digest(rows),
        "input": info,
        "rules": lab_plan.digest(RULES),
    }


def tokens(seed, tok):
    rows = generate(seed)
    ids, info = spacing_inputs.encode(rows, tok)
    for k in range(48):
        for i, j, n in PREFIXES:
            x, y = ids[4 * k + i], ids[4 * k + j]
            check(x[:n] == y[:n] and tok.decode([x[55]]) == "]", "shared prefix")
    return ids, contract(seed, rows, info)


if __name__ == "__main__":
    history()
    with redirect_stdout(sys.stderr):
        tok = preflight.check_tokenizer(Path(sys.argv[1]))
    print(json.dumps({s: tokens(s, tok)[1] for s in SEEDS}, indent=2))
