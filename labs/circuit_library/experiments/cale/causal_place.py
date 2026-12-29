"""Cross candidate identity with digit order and decimal place."""

import random

from experiments.cale import causal_digits as prior
from experiments.cale import preflight
from experiments.cale.causal_stats import check

NAME = "place-29"
SEED = 280069
PREVIOUS = (
    *prior.natural.PREVIOUS,
    prior.natural.SEED,
    prior.timing.wording.SEED,
    prior.timing.SEED,
    prior.kernel.SEED,
    prior.latitude.SEED,
    prior.SEED,
)
weight = prior.weight
FORMS = ("xy", "xyz", "xy.z", "x.yz")
CELLS = tuple(
    f"{group}_{slot}"
    for group in ("pair", "other")
    for slot in ("first", "middle", "last")
)
ARMS = (
    "base",
    "noop",
    "native",
    "all_digits",
    *CELLS,
    "without",
    "scaled",
    "restore",
    "point",
)
RULES = {
    "seed": SEED,
    "selection": weight.LOCK,
    "model": preflight.REVISION,
    "forms": list(FORMS),
    "arms": list(ARMS),
    "design": "48 independent four-number lists, two right-count templates and ranks in Korean and English. Keep option layout and first two digits fixed. Append a nonzero digit drawn once per item, then move the decimal point without changing any digits. Rank donors differ only by 1 vs 2. Use the original K15 intervention of digits-28. Identify every number token by editing digits in displayed options and checking decoding.",
    "interventions": "Filter changed head 30/31 outputs to candidate pair (last two list values, same for either rank) vs remaining pair, crossed with digit position. Middle empty in two-digit form. Also period only and all digits except candidate last. Reassemble all digits exactly. Match total perturbation norm of other final digits to candidate final digits per item within 3% after actual dtype conversion.",
    "tests": "Per form and language require >25% baseline accuracy, positive margin, positive all-digit and pair-last effect, and pair-last beating other-last, scaled-other and all preceding pair cells. Require removal (all minus without) positive. All named effects and contrasts need paired-list 95% lower bound above zero plus both template means and rank means positive. 10000 stratified paired draws. Claim last over units only when both decimals pass, and report all four separately. Test candidate-by-place interaction independently as last-minus-first in pair minus last-minus-first in other, same signed criteria. Report all data and subset both base answers correct descriptively.",
}


def fresh(seed, *extra):
    raw = prior.length.inputs(seed, *PREVIOUS, *extra)
    return [r for r in raw if r["form"] == "short_right"]


def format_value(x, z, form):
    values = dict(zip("xyz", [*str(x), str(z)], strict=True))
    return "".join(values.get(c, c) for c in form)


def make(r, form, seq, opts):
    q = r["question"].replace(str(r["list"]), "[" + ", ".join(seq) + "]")
    check(
        str(r["list"]) in r["question"]
        and len(set(opts)) == 4
        and set(opts) == set(seq),
        "number substitution",
    )
    return dict(
        r,
        question=q,
        id=f"place-{form}-" + r["id"],
        form=form,
        list=seq,
        options=opts,
        gold=opts.index(seq[-r["k"]]),
        candidate=[x in seq[-2:] for x in opts],
    )


def validate(data, forms):
    check(len(data) == 768 and len({r["id"] for r in data}) == 768, "missing rows")
    for lang in ("ko", "en"):
        for form in forms:
            chosen = [r for r in data if r["lang"] == lang and r["form"] == form]
            check(
                len(chosen) == 96
                and all(
                    sum(col) == 48
                    for col in zip(*(r["candidate"] for r in chosen), strict=True)
                ),
                "unbalanced slots",
            )
    for a, b in zip(data[::2], data[1::2], strict=True):
        check(
            a["candidate"] == b["candidate"]
            and a["options"] == b["options"]
            and a["list"] == b["list"]
            and (a["k"], b["k"]) == (1, 2),
            "bad grouping",
        )
    return data


def rows():
    data = []
    raw = fresh(SEED)
    rng = random.Random(SEED)
    assigned = {}
    for j in range(0, len(raw), 2):
        row = raw[j]
        block = row["block"]
        if block not in assigned:
            assigned[block] = dict(
                zip(row["list"], rng.sample(range(1, 10), 4), strict=True)
            )
        for f in FORMS:
            lookup = {str(x): format_value(x, z, f) for x, z in assigned[block].items()}
            seq = [lookup[str(x)] for x in row["list"]]
            opts = [lookup[x] for x in row["options"]]
            for r in raw[j : j + 2]:
                data.append(make(r, f, seq, opts))
    return validate(data, FORMS)


def contract():
    return RULES | {"rows": prior.natural.digest(rows())}
