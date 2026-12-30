"""Precommit conditional late-expert crossings and a quantized P restoration on new lists."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_clove as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES, PANELS = old.ROOT, old.PRIOR, old.FRAMES, old.PANELS
LETTERS = old.LETTERS
SEED = 587561
FAMILY = 131072
EDGES = {k: (a, "ref" if b == "full" else b) for k, (a, b) in old.EDGES.items()}
TURNS = old.TURNS
FIRST = old.FIRST
MODES = (*FIRST, *old.CELLS, *(e + "." + t for e in EDGES for t in TURNS))
CHANNELS = (116, 129)
CUBE = tuple(f"{i:03b}" for i in range(8))
EXTRA = ("fixed", *(str(j) + k for j in CHANNELS for k in ("before", "after", "one")))
FACTORS = {
    "total": ("111", "000"),
    "shared0": ("011", "000"),
    "shared1": ("111", "100"),
    **{f"value{h}{g}": (f"{h}1{g}", f"{h}0{g}") for h in range(2) for g in range(2)},
    **{f"gate{h}{v}": (f"{h}{v}1", f"{h}{v}0") for h in range(2) for v in range(2)},
    **{f"favor{h}": (f"{h}10", f"{h}01") for h in range(2)},
}
EXPERT = (
    *FACTORS,
    "native",
    *(f"{k}{j}" for j in CHANNELS for k in ("without", "need", "only")),
    "specific",
)
P_EDITS = ("common", "split", "both")
EARLY = ("total", *P_EDITS, "givenCommon", "givenSplit", "interaction")
FIELDS = ("gap", "target", "partner", "dominance", "strict", "margin")
TAILS = 16 * 6 * (2 * len(FIELDS) * (len(EDGES) * len(EXPERT) + 2 * len(EARLY)) + 2 * 2)
PLAN = {
    "index": 561,
    "seed": SEED,
    "prior": lab_plan.digest(old.PLAN),
    "family": FAMILY,
    "tails": TAILS,
    "edges": EDGES,
    "modes": MODES,
    "channels": CHANNELS,
    "cube": CUBE,
    "extra": EXTRA,
    "comparison": FACTORS,
    "late": EXPERT,
    "early": EARLY,
    "metrics": FIELDS,
    "561": "Two 96-stem panels each for BD and AC, two polar wordings and both cues, same 557 mixed-case population. Hold out unordered case-sensitive middle four, first and last five and whole sets through 560. Report folded-case overlap. Exclude no individual errors. Reuse 557 U,R and 414 P without refitting. Physically edit 36 and 38 as in 557 with 36 intact during 38 edits. Archive on disk and check state recovery, 40 permutations and all final logits.",
    "562": "Last-position edge from empty to U or R and from its complement to native. Compare with both 557 rotations at each starting point. Test signed gap, both raw ending logits, abs(partner change) minus abs(own change), strict full-vocabulary wins, correct lead. Predict U lowers the partner and raises the gap while R does the opposite, in B and D last. Require dominance for the stronger competitor claim. On first, gap still concerns the two endings but wins and margin use the first letter.",
    "563": "Cross recipient H (residual, routed contribution, final gain), ungated shared output V, outer sigmoid G at endpoints 0 and 1. Compare changing V with each G, G with each V, and 10 minus 01 at both H. Test whole shared change, and 560's native-clamp difference. Predict the shared gap effect on D in both hosts, same sign V and favor, with weaker or absent evidence on B. Require direct contrasts for any preference. Also remove the actual down projection column 116 then 129, one at a time on both V inputs, holding H,G at destination. Test V with deletion, original V effect minus that, the difference between these losses and changing just the chosen intermediate activation on source V. Predict loss via 116 in BD and compare against 129, previously linked to AC. Check original weights after each disk reload and exact V replay for every endpoint.",
    "564": "For 36.22 versus token rotations or 21 and 23, record P alignment and common vs antisymmetric squared errors once per pair. Predict larger split energy on last. At input 39 change the final P coordinate back to native under common correction, half-difference correction, or both. Use monotone bisection of the BF16 scalar step, choose lowest projection residual including ordinary casting, and disclose angular spread. Require relative scalar RMS error <=2% on each arm and control per ending and worker. Test corrected minus uncorrected, both conditional additions and interaction. Predict positive split rescue and contrast against controls. Require significant negative live gap loss for total mediation. A successful scalar clamp does not prove a pure directional intervention.",
    "test": "Use 557 eligibility and signed paired tests, p<0.025/131072 for both signs against zero and each absolute control; positive net each 24. Check rotations within 5 percent norm and 0.05 absolute cosine on all workers, endings and prefix/final. Test each panel first then require same signs across two panels and both wordings. Paired 10000 bootstraps per cell. Require a direct test of changes for channel or component differences. Do not claim exclusivity on a null.",
}


def history():
    five, six, middle = old.history()
    for a, b in old.pairs():
        five.update(frozenset(x) for x in (a[:5], a[1:], b[1:]))
        six.update(map(frozenset, (a, b)))
        middle.add(frozenset(a[1:5]))
    return five, six, middle


@lru_cache(maxsize=1)
def pairs():
    five, six, middle = history()
    pools = {
        k: [
            (*upper, low.lower())
            for upper in itertools.combinations(LETTERS, 2 if k == "one" else 1)
            for low in LETTERS
            if low not in upper
        ]
        for k in ("one", "AC", "BD")
    }
    rng = random.Random(SEED)
    for pool in pools.values():
        rng.shuffle(pool)
    rows = []
    for k in range(384):
        label = PANELS[k % 4][:2]
        others = "BD" if label == "AC" else "AC"
        part = k // 4 % 4
        distractor = others if part % 2 else others[part // 2]
        pool = pools[label if part % 2 else "one"]
        for i, triple in enumerate(pool):
            seq = (*triple, *distractor)
            m = frozenset(seq)
            ending = {m | {ch} for ch in label}
            if m in middle or not ending.isdisjoint(five):
                continue
            for first in rng.sample(LETTERS, len(LETTERS)):
                prefix = m | {first}
                full = {prefix | {c} for c in label}
                if (
                    first in m
                    or first.lower() in m
                    or prefix in five
                    or not full.isdisjoint(six)
                ):
                    continue
                stem = first + "".join(rng.sample(seq, 4))
                rows.append([stem + c for c in rng.sample(label, 2)])
                five.add(prefix)
                five.update(ending)
                six.update(full)
                pool.pop(i)
                break
            else:
                continue
            break
        check(len(rows) == k + 1, f"unused sets {k}")
    return [pair for j in range(4) for pair in rows[j::4]]


@lru_cache(maxsize=1)
def spec():
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-clove-inputs.json").read_bytes()),
        "557 reference",
    )
    return {
        "index": ref["index"],
        "block": 0,
        "previous": lab_plan.digest(ref),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
