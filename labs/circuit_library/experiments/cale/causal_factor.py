"""Separate donor question rank, selected number and physical answer slot."""

import itertools

from experiments.cale import causal_place as place
from experiments.cale import causal_unique as unique
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "factor-31"
SEED = 280071
weight = place.weight
FORMS = ("plain", "display", "source", "both")
FACTORS = ("rank", "value", "slot")
ARMS = (
    "base",
    "noop",
    *(f"f{i}" for i in range(1, 8)),
    "other",
    "scaled",
    "window",
    "without",
    "restore",
)
LETTERS = "ABCD"

RULES = {
    "seed": SEED,
    "selection": weight.LOCK,
    "model": preflight.REVISION,
    "arms": list(ARMS),
    "factors": list(FACTORS),
    "design": "48 fresh four-item lists, two languages, two right-count ranks. Independently exchange the last two numbers in the source list and in the displayed choices. Same physical candidate slots, balanced over layouts. With natural activations at layer 21, transplant both heads 30/31 at final digits of both candidate slots only. Align by physical position. The unmodified receiver runs all other computation.",
    "factorial": "Cross all three donor variables. f1 changes rank only, f2 number only, f4 physical slot and letter only. f7 is a rank reversal at fixed list and choices. Report all single and combined interventions. For each bit take the mean paired difference of toggling that bit over all four settings of the others. Scores are always relative to receiver answers. This is a test of transfer, not a probe trained on labels.",
    "checks": "At fixed layout use the rank reversal donor to test other two final digits and match their output change to candidate change within 3% norm. Send both heads throughout the option-to-readout window; hold candidate final digits at receiver values; restore from f7 exactly. Require original >25% accuracy and positive preference per layout per language. Local transfer criterion: positive f7 and f7 minus absolute scaled control. Mediation criterion separately requires positive window and window minus without.",
    "test": "Every signed test requires positive paired 95% lower bound plus positive means per template, rank and layout. Use 10000 stratified paired-list draws. An axis wins only if local criterion passes and its marginal is positive and greater than each other marginal in absolute magnitude (absolute per item before averaging). Both languages must agree. Report winner minus signed rivals separately, both-original-correct subset descriptively. No claim of exclusivity.",
}


def render(r):
    options = "  ".join(
        f"{c}) {v}" for c, v in zip(r["letters"], r["options"], strict=True)
    )
    return r["question"] + "\n" + options + "\nAnswer with one letter only."


def swap(values, i, j):
    out = list(values)
    out[i], out[j] = out[j], out[i]
    return out


def donor(row, code):
    a, b, c = (int(bool(code & i)) for i in (1, 2, 4))
    return row ^ (a + 2 * (b ^ c) + 4 * (a ^ b))


def generate(seed, letter, *extra):
    raw = place.fresh(seed, place.SEED, unique.SEED, *extra)
    data = []
    for i in range(0, len(raw), 2):
        pair = raw[i : i + 2]
        left, right = (x["gold"] for x in pair)
        group = []
        for j, (a, b) in enumerate(itertools.product((0, 1), repeat=2)):
            for x in pair:
                seq = list(map(str, x["list"]))
                opts = x["options"]
                labels = list(LETTERS)
                if letter:
                    if a:
                        opts = swap(opts, left, right)
                    if b:
                        labels = swap(labels, left, right)
                else:
                    if a:
                        seq = swap(seq, 2, 3)
                    if b:
                        opts = swap(opts, left, right)
                r = place.make(x, FORMS[j], seq, opts)
                slot = r["gold"]
                r.update(
                    slot=slot,
                    gold=LETTERS.index(labels[slot]),
                    letters="".join(labels),
                    matched=opts[slot],
                )
                group.append(r)
        for ix, row in enumerate(group):
            for code in range(8):
                alt = group[donor(ix, code)]
                names = ("k", "slot", "gold") if letter else ("k", "matched", "slot")
                check(
                    all(
                        (row[key] != alt[key]) == bool(code & (1 << t))
                        for t, key in enumerate(names)
                    )
                    and row["candidate"] == alt["candidate"],
                    "invalid donor",
                )
        data.extend(group)
    return place.validate(data, FORMS)


def rows():
    return generate(SEED, False)


def contract():
    data = rows()
    check(all(render(r) == lab_plan.text(r) for r in data), "noncanonical order")
    return RULES | {"rows": lab_plan.digest([data, [render(r) for r in data]])}
