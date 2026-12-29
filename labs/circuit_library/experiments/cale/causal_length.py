"""Disentangle left index and end-relative rank with a shared index of four."""

import random

from experiments.cale import causal_notation as notation
from experiments.cale import causal_weight as weight
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "length-19"
SEED = 280058
FORMS = ("short_left", "short_right", "long_left", "long_right")
ARMS = (
    "base",
    "self",
    "local",
    "near",
    "far",
    "other_near",
    "other_far",
    "rotate",
    "full",
    "stop",
    "repair",
    "noop",
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "forms": list(FORMS),
    "arms": list(ARMS),
    "design": "48 new paired lists per language. Short [a,b,c,d], long [x,a,b,c,d] or [x,a,b,d,c]. Balance reversal within each template. Same four displayed values in the same order, two languages, two prompt panels. Target last vs penultimate. Left index 4 means last in short and penultimate in long. Right prompts use 1 and 2. Align actual first option digit and measure the last real readout, never padding.",
    "routes": "Use natural signals up to layer 21. Exchange only the space before the first option value, only via key 15 at first digit and four fixed output heads. Near and far use other length, same counting convention, same and opposite end rank. Other uses the opposite count convention too. Local reverses rank within length. Rotate is a tangent direction control on far relative to base, match normalized step within 5%. Full sends far through receiver keys 13-15 at first three positions. Stop restores the single key, repair adds it back. Check full=repair, self=noop=base.",
    "primary": "In left prompts at left index 4, far preserves left index while changing end rank. Near changes left index while preserving end rank. Opposite-minus-original margin on far minus near above zero favors relative rank, below favors absolute. Require both transfer directions individually with 95% paired lower >0 or upper <0, same sign per panel and each reversal stratum, all applicable native forms >25% accurate and mean preference >0. Require mean raw movement above zero for the winning arm in each direction. Otherwise unresolved. Both languages required.",
    "path": "On the same left-index-4 subset test far minus absolute rotated movement, and full minus stop. Separately require lower 95% bounds >0 with both directions and panels positive. Report loss of generalization even when rank contrast passes. Right-count and cross-notation comparisons descriptive. 10000 paired-list draws stratified by panel.",
}


def fresh(seed, *prior):
    b = notation.binding
    c = b.cross
    return c.link.fresh(seed, c.link.SEED, c.SEED, b.SEED, notation.SEED, *prior)


def inputs(seed, *prior):
    raw = fresh(seed, *prior)
    rng = random.Random(seed)
    added = {}
    data = []
    for i in range(0, len(raw), 4):
        row = raw[i]
        n = row["block"]
        short = row["list"]
        if n not in added:
            added[n] = rng.choice(
                [z for z in range(10, 100) if z // 10 not in {a // 10 for a in short}]
            )
        reverse = (n // 4 + n % 4) % 2 == 1
        long = [added[n], *short[:2], *(short[-2:][::-1] if reverse else short[-2:])]
        for form in FORMS:
            seq = short if form.startswith("short") else long
            for r in raw[i : i + 2]:
                k = r["k"]
                result = notation.binding.cross.link.layout(r, 0, n % 4)
                left = form.endswith("left")
                idx = len(seq) + 1 - k if left else k
                parts = r["question"].splitlines()
                parts[1] = notation.phrase(
                    r["lang"],
                    r["panel"],
                    5 - idx if left else k,
                    "left" if left else "digit",
                )
                parts[2] = parts[2].replace(str(short), str(seq))
                data.append(
                    dict(
                        result,
                        id=f"length-{form}-{r['id']}",
                        question="\n".join(parts),
                        list=seq,
                        form=form,
                        index=idx,
                        reverse=reverse,
                        gold=result["options"].index(str(seq[-k])),
                    )
                )
    check(
        len(data) == 768 and sum(r["reverse"] for r in data) == 384,
        "unbalanced length pairs",
    )
    return data


def rows():
    return inputs(SEED)


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest(data),
        "prompts": lab_plan.digest([lab_plan.text(r) for r in data]),
    }
