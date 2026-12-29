"""Confirm the space-to-key path, independently balancing first label and answer."""

from experiments.cale import causal_edge as edge
from experiments.cale import causal_weight as weight
from experiments.cale import lab_plan, preflight

NAME = "link-15"
SEED = 280054
KEYS = (13, 14, 15)
PARTS = (
    "space",
    "key",
    "stop",
    "repair",
    "record",
    "rotate",
    "first",
    "second",
    "third",
    "lead",
    "rest",
)
ARMS = (
    "base",
    "question",
    "ignored",
    "double",
    *(f"{v}-{k}" for v in ("hold", "send") for k in PARTS),
    "noop",
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "keys": list(KEYS),
    "arms": list(ARMS),
    "prompt": "48 new lists, two languages, two templates, positions 1 and 2 from right, two record IDs. Balance first displayed letter by panel and answer slot across panels. Same index interchange after ordinal and before first option digits at cut 19 as before. Only emit four selected value heads on receiver at 21.",
    "intervention": "Before convolution exchange ONLY the single space immediately preceding first displayed value. Restore prefix scan arguments. Space retains all resulting receiver differences, key only K heads 13/14/15 at the three affected receiver tokens, stop restores those keys, repair adds the saved keys back to stop. Require exact repaired scores. Check distance >2 null. Secondary first, second and third receiver positions, key 15 alone or keys 13+14.",
    "controls": "Record swaps only record ID in the matching base or interchanged question via same path. Rotate the actual space-induced K movement in each active head at each affected position to an orthogonal tangent direction, retaining angular distance and raw target length. Check normalized K displacement after dtype conversion within 5% relative length error per example pooled over changed heads and positions.",
    "test": "Require positive original preference and >25% accuracy in each language. For each language and hold/send, require paired 95% lower >0 for key effect against absolute record and absolute rotated effects, and for space minus stop. Key and space minus stop positive in both directions and panels. Key must retain >=half space in both panels. 10000 stratified paired-list draws. Time and single-key results descriptive. No claim of sole mediation or storage.",
}


def fresh(seed, *earlier):
    s = edge.slots
    return s.write.fresh(seed, s.write.SEED, s.SEED, edge.SEED, *earlier)


def layout(r, offset, slot):
    """Fix physical answer slots before rotating labels in the displayed choices."""
    v = [str(x) for x in r["list"]]
    options = [""] * 4
    first = (slot + offset) % 4
    second = (first + 1 + r["block"] // 4 % 3) % 4
    options[first], options[second] = v[-1], v[-2]
    remaining = iter(v[:2] if r["block"] % 2 else v[1::-1])
    options = [x or next(remaining) for x in options]
    return dict(
        r,
        options=options,
        gold=(first, second)[r["k"] - 1],
        letter=edge.LETTERS[offset],
    )


def rows():
    data = []
    for row in fresh(SEED):
        i = row["block"]
        r = layout(row, (i // 4 + 2 * row["panel"] + i % 4) % 4, i % 4)
        r["id"] = f"link-{r['letter']}-{row['id']}"
        data.append(r)
    return data


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest(data),
        "prompts": lab_plan.digest([edge.text(r) for r in data]),
    }
