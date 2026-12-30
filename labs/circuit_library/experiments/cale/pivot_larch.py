"""A held-out causal crossover at the inputs and outputs of MLP 39."""

import hashlib
import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_alder as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
PANELS, GROUPS = old.PANELS, old.old.GROUPS
NATIVE, SWAPS, SOURCES, EDITS = old.NATIVE, old.SWAPS, old.SOURCES, old.EDITS
CAL = old.CAL
REFERENCE = "5b9cc0f9db6b2b38e6ff4b32ca0295e95194e1e9f53f89e8e451de572f334b54"
SEED = 291701
FAMILY = 32768
ROUTES = ((0, 1), (0, 2), (0, 3), (3, 3))
BITS = {"value.direct": 1, "value.attention": 2, "gain.direct": 4, "gain.attention": 8}
EXPERT = {"input": 1, "router": 2, "shared": 4}
NAMES = tuple(f"z{z}.m{m}" for z in (0, 3) for m in range(16)) + tuple(
    f"z{z}.m{m}" for z in (1, 2) for m in (0, 5 * z, 15)
)
MIXES = tuple(f"z{z}.q{q}.e{i}" for z, q in ROUTES for i in range(1, 7))
NULLS = tuple(f"q{q}.{side}" for q in (1, 2, 3) for side in ("plus", "minus"))
PLAN = {
    "version": 461,
    "seed": SEED,
    "family": FAMILY,
    "previous": REFERENCE,
    "calibration": CAL,
    "frames": FRAMES,
    "panels": PANELS,
    "sources": SOURCES,
    "bits": BITS,
    "expert": EXPERT,
    "names": NAMES,
    "mixes": MIXES,
    "nulls": NULLS,
    "461": "96 unseen middles paired for ordinary AC and B/D-initial AC. 96 separate unused middles for unmatched BD. No between-panel sign tests. All five/six-letter sets are new. Cross direct residual D and attention A into the layer 39 MLP. H0 native, H1 changed carry with original layer 38 MLP write (including 404) held. Zq=H[q&1]+A[q>>1], A includes its gain. Rerun MLP on each Z. Score L=C(original)-C(protected) at the last position. Focus ordinary C ending, first cue, +36 with 453 calibration. Require effects on all four wordings separately, also test B/D starts and D endings. Report both questions, paired AC swap, fixed +36, two rotated input and two perpendicular decoder controls. Never select items on scores. Report overall L drift, strict accuracy and margin.",
    "462": "Read MLP writes on a fixed Z0 or Z3. Mq is value(q) times gain(q). At each base test total M3-M0, direct alone M1-M0 and last M3-M2, attention alone M2-M0 and last M3-M1, interaction and direct minus attention. Require total, both matching marginal signs and over both null types for a positive route. Claim dominance only with a positive direct-competitor contrast on both bases (converse for attention). Separately require Mq-M0 at base 0 over both equal-distance rotations of the entire Mq-M0 vector for downstream specificity. Report actual Zq+Mq, full-natural-with-404-clamp and recovered effects separately.",
    "463": "Cross the four MLP values with the four vector gains in both contexts. Test value only and last, gain only and last, value vs gain and Shapley averages over all 24 orders of the four input bits. For each routed expert crossover (Z0 with q1,q2,q3 at native gain, Z3 with q3 at changed gain), recompute all eight combinations of expert input, selection including coefficients, shared write including gate. Test signed permutation-average shares over 6 orders, signed pairwise differences. Report single and leave-one-out changes and routing statistics. A passing share is a conditional causal contribution, not an isolated circuit.",
    "464": "Statistics on the right ending only, C or D. For each of 3 panels x 4 wordings x 2 cues x 2 perturbations, each signed contrast against zero and both absolute row and input controls in each direction. Also both signs vs each downstream control for the three Mq-M0 differences, separately from upstream eligibility. Test actual carry drift, fixed readout with M0 and M3 at both Z0/Z3, and full 404 clamp. Require p<.025/32768 excluding ties, net positive in all four 24-stem blocks. Every positive pathway conclusion requires 453 native eligibility and protection on both cues, matched upstream and row geometry, full restoration and replay. Downstream claims additionally require matched downstream write geometry within 5 percent per worker and ending. Verify prefix and all non-C scores, stored undo, calibrated identity and independent raw reconstruction. No uniqueness or additivity assumed.",
}


@lru_cache(maxsize=1)
def history():
    base, full, middle = old.history()
    for group in old.pairs():
        for pair in group:
            for w in pair:
                base.update([frozenset(w[:-1]), frozenset(w[1:])])
                full.add(frozenset(w))
                middle.add(frozenset(w[1:5]))
    check(len(middle) == 2112, "all prior middles")
    return frozenset(base), frozenset(full), frozenset(middle)


@lru_cache(maxsize=1)
def pairs():
    before, full, middle = history()
    seen = set(before)
    rng = random.Random(SEED)
    alphabet = "EFGHIJKLMNOPQRSTUVWXYZ"
    pool = list(itertools.combinations(alphabet, 4))
    rng.shuffle(pool)
    choices = []
    for mid in pool:
        if frozenset(mid) in middle:
            continue
        m = "".join(rng.sample(mid, 4))
        avail = {k for k in "ABCD" if frozenset(m + k) not in before}
        choices.append((m, avail))
    check(sum(len(a) == 4 for _, a in choices) == 55, "common capacity")
    groups = [[] for _ in PANELS]
    used = set()

    def append(m, prime):
        letterset = "AC" if prime else "BD"
        if prime and any(frozenset(prime + m + k) in full for k in letterset):
            return False
        for y in rng.sample(alphabet, len(alphabet)):
            if (
                y in m
                or frozenset(y + m) in seen
                or any(frozenset(y + m + k) in full for k in letterset)
            ):
                continue
            order = rng.sample(range(2), 2)
            for g in (1, 2) if prime else (0,):
                start = prime if g == 2 else y
                groups[g].append([start + m + letterset[j] for j in order])
            seen.add(frozenset(y + m))
            used.add(m)
            return True
        return False

    # Preserve the paired AC comparison and balance initial letters. Reserve
    # middles with both possible starts for cases missing a single-start match.
    for i in range(96):
        prime = "BD"[i % 2]
        check(
            any(
                append(m, prime)
                for m, a in sorted(choices, key=lambda t: len(t[1]))
                if m not in used and set("AC" + prime) <= a
            ),
            "paired AC",
        )
    for m, a in choices:
        if len(groups[0]) == 96:
            break
        if m not in used and set("BD") <= a:
            append(m, None)
    check(len(used) == 192 and all(len(x) == 96 for x in groups), "new stems")
    return list(itertools.chain.from_iterable(groups))


@lru_cache(maxsize=1)
def spec():
    check(
        hashlib.sha256((ROOT / "pivot-alder.json").read_bytes()).hexdigest()
        == REFERENCE,
        "reference",
    )
    return {
        "index": old.spec()["index"],
        "block": 0,
        "prior": lab_plan.digest([old.spec(b) for b in range(4)]),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
