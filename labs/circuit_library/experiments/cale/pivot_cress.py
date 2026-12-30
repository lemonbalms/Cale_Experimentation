"""Lock a residual direction, operation-agnostic donors and new control lists."""

import json
import random
import string
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_cassia as old
from experiments.cale.causal_stats import check

ROOT = old.ROOT
SEED = 778597
FAMILY = old.FAMILY
READER = old.READER
GROUPS = old.GROUPS
LABELS = old.LABELS
CONTEXTS = ("change", "same", "absent")
CODES = (("BX", "XB"), ("BB", "XX"), ("XY", "YX"))
CUE = old.CUE
ROWS = (140, 386, 119)
MOVES = ("up", "other", "fixed", "gate", "both")
PATHS = ("part", "need")
FAMILIES = {"rotate": (0, 1, 2), "peer": (0, 3, 4)}
FIELDS = old.FIELDS
TAILS = 24 * 2 * 6 * (len(FIELDS) + 2 * 2 * (len(FIELDS) + 1)) + 2 * 6
PLAN = {
    "study": 597,
    "seed": SEED,
    "previous": lab_plan.digest(old.PLAN),
    "rows": ROWS,
    "reader": READER,
    "templates": old.old.TEMPLATES,
    "cue": CUE,
    "codes": CODES,
    "moves": MOVES,
    "paths": PATHS,
    "families": FAMILIES,
    "fields": FIELDS,
    "family": FAMILY,
    "tails": TAILS,
    "597": "Use the mean FP64 derivative of the continuous shared up readout w.r.t. its 8192-wide residual input before group RMS and learned mixing. Average over all 1536 original edge prompts from 593. No new labels. Normalize and archive 140 plus independent reference rows 386 and 119, finite-difference check, load unchanged. Two independent panels of 96 fresh stems each. Each stem generates six lists, two instructions, first and last questions. X,Y distinct and not B. No exclusions. Retain previous up140 reader. Report hits, ties and both classes of errors, require 87/96 and 21/24 in every quarter to claim readout transfer per cell.",
    "598": "Regardless of letters and outcomes replace up140 with the opposite cue value on that list. Compare with one random old same-cue and wording value sampled with replacement from the 384 prior 593 edge examples per cue and wording by fixed seed, and fixed BF16 prior reader threshold. Gate and product transplants separately. Track strict accuracy, true margin, B (signed toward target B class) and gap from the true letter to the other edge (BB uses X and XX uses B). Directional tests for up against both absolute controls. Primary pooled strict change per stem sums all 24 prompts, no exclusions, beats zero and both absolute controls in each panel and requires no net loss in any pattern for general benefit. Report wins lost and gained and ties. Do not infer an unsupervised correction policy.",
    "599": "Swap only the rank-one projection of the opposite 38 pre-MLP residual A minus host A. Separately send the whole A and subtract the result holding that projection back. Other writes and all channels except host up140 fixed. Reconstruct both original A endpoints exactly, including removal and add-back. Require both isolating and holding back to pass on up toward donor and on host-oriented gap across both placements, cues, panels, wordings and both control families on BX/XB. Predict positive up, positive gap. Negative gap supports the alternative. Report full versus retained response, norms and cross-talk. Claim majority only if each such cell recovers and removes >=50% of positive mean full-A effect at both outcomes. Measure same and absent cases separately. Controls rotate actual residual moves +/-90 degrees and map to the two peer tangents, equal length after BF16 per worker and placement (0.95-1.05 and rotated |cos| <=0.05).",
    "600": "Repeat the isolated up, isolated gate and joint factor transplants. Decompose exact real-valued product difference before BF16, check rounded product. Test descriptive cancellation criterion for BX/XB in each panel, cue, order and wording: absolute mean joint product change smaller than half of larger absolute single-factor mean, and same for B score. No tuning. Confirm exact original full-vocabulary logits, layer weights and restoration. Sliced causal tests require original and opposite cue >=80/96 strict with >=17/24 and positive mean true margin each quarter. Both signs, paired exact sign tests vs zero and absolute controls with quarter consistency, alpha .025/131072, 10000 paired bootstrap draws. Pooled effects never replace sliced gates.",
}

indices = old.indices


def position(i):
    return 5 * (i % 2)


def variants(w):
    m, x, y = w[:4], w[4], w[5]
    return (
        ("B" + m + x, x + m + "B"),
        ("B" + m + "B", x + m + x),
        (x + m + y, y + m + x),
    )


@lru_cache(maxsize=1)
def stems():
    _, six, _ = old.old.old.history()
    for a in range(2):
        for b in range(2):
            six.update(frozenset(x) for pair in old.old.old.words(a, b) for x in pair)
    for i in range(0, 24, 6):
        six.update(frozenset(x) for pair in old.old.words(i) for x in pair)
    six.update(frozenset(x) for panel in old.stems() for pair in panel for x in pair)
    seen = {frozenset(c.upper() for c in word) for word in six}
    rng = random.Random(SEED)
    out = []
    for _ in range(200000):
        w = "".join(rng.sample(string.ascii_uppercase[4:], 6))
        fresh = {frozenset(x) for pair in variants(w) for x in pair}
        if len(fresh) == 4 and seen.isdisjoint(fresh):
            out.append(w)
            seen.update(fresh)
            if len(out) == 192:
                return out
    raise RuntimeError("not enough disjoint sets")


def words(i):
    panel, c, _, _ = indices(i)
    return [variants(w)[c] for w in stems()[96 * panel : 96 * (panel + 1)]]


def donors(i, job):
    rng = random.Random(SEED + 1 + 3 * i + job)
    return [rng.randrange(384) for _ in range(64)]


def rival(i):
    _, k, _, cue = indices(i)
    return [
        [
            (w[5 * (1 - cue)] if k != 1 else (x[4] if z == 0 else "B"))
            for z, w in enumerate(row)
        ]
        for row, x in zip(
            words(i), stems()[96 * (i // 12) : 96 * (i // 12 + 1)], strict=True
        )
    ]


def encode(tok, job):
    task = old.old.prompts.prev.prev.prev.p.task.encode
    out = []
    for i in range(24):
        cue, token = CUE[position(i)]
        template = ((old.old.TEMPLATES[i // 2 % 2], (cue, "last")),)
        ref = task(tok, "ABCDEF", template)[0]
        check(len(ref) == 64 and ref[23] == token, "cue")
        rows = []
        for pair in words(i)[job::3]:
            for w in pair:
                seq = task(tok, w, template)[0]
                expected = ref.copy()
                expected[40:56:3] = [ord(c) - 33 for c in w]
                check(seq == expected, "token alignment")
                rows.append(seq)
        check(len(rows) == 64, "coverage")
        out.append(rows)
    return out


@lru_cache(maxsize=1)
def spec():
    v = old.spec()
    check(
        v == json.loads((ROOT / "pivot-cassia-inputs.json").read_bytes())
        and TAILS <= FAMILY,
        "prior design",
    )
    return {
        "index": v["index"],
        "previous": lab_plan.digest(v),
        "plan": lab_plan.digest(PLAN),
        "block": 0,
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
