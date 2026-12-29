"""Which digits read the changed state? Compare slot, place, and candidate membership."""

from experiments.cale import causal_kernel as kernel
from experiments.cale import causal_latitude as latitude
from experiments.cale import causal_length as length
from experiments.cale import causal_natural as natural
from experiments.cale import causal_timing as timing
from experiments.cale import preflight
from experiments.cale.causal_stats import check

NAME = "digits-28"
SEED = 280068
weight = natural.weight
FORMS = length.FORMS
ARMS = (
    "base",
    "noop",
    "native",
    "later",
    "choices",
    "tail",
    "digits",
    "separators",
    "all_digits",
    "tens",
    "ones",
    "possible",
    "other",
    "restore",
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "arms": list(ARMS),
    "design": "Repeat first-option digit key 15 transfer and later-token comparisons of timing-25 with independent 48 list pairs, two lengths, two count sides and ranks, two languages. Native uses only heads 30,31. Check native later split by union of rest of choices and answer suffix, rest of choices split by later digits and separators.",
    "test": "After replicating choices over tail and later digits over separators, restrict changed outputs to eight option digits (including the first receiver). Split into two equally sized groups by place: tens vs ones. Separately split into four digits of the last two list values vs four digits of the other two options. Candidate pair is identical for rank 1 and 2, computed without gold from list and option layout. Require each slot is a candidate exactly half the time per form per language. Assert exact reconstruction on both splits. Full answer intervention and first digit transfer are distinct.",
    "criteria": "Same signed gate as timing-25 on each comparison. Require each language baseline >25% and positive native preference in every form. Per language, positive total, winning component and winner minus counterpart in every length/side form, rank and template with pooled two-sided paired 95% lower bound above zero. Both languages must agree. 10000 paired-list draws stratified by template. Report interactions. These contrasts are conditional on transfer; token groups are per-question analysis masks.",
}


def rows():
    data = length.inputs(
        SEED,
        *natural.PREVIOUS,
        natural.SEED,
        timing.wording.SEED,
        timing.SEED,
        kernel.SEED,
        latitude.SEED,
    )
    for row in data:
        pair = set(map(str, row["list"][-2:]))
        row["candidate"] = [x in pair for x in row["options"]]
        check(sum(row["candidate"]) == 2, "wrong membership")
    for g in ("en", "ko"):
        for f in FORMS:
            group = [r["candidate"] for r in data if r["lang"] == g and r["form"] == f]
            check(
                all(sum(t) == len(group) // 2 for t in zip(*group, strict=True)),
                "slot imbalance",
            )
    return data


def contract():
    a = rows()
    return RULES | {"rows": natural.digest(a)}
