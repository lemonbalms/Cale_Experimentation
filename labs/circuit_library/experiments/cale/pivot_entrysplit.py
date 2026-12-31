"""Separate the two inherited suffix states from the two direct write paths."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_lagflow as prior
from experiments.cale import pivot_readstage as prev
from experiments.cale.causal_stats import check

w = prior.w
ROOT, ROWS, ORIGINS, PAIRS, LEVELS = (
    prior.ROOT,
    prior.ROWS,
    prior.ORIGINS,
    prior.PAIRS,
    prior.LEVELS,
)
SHA, BASE = prior.SHA, prior.BASE
SEED, DRAWS, FAMILY = 778806, 10000, 4096

GROUPS = (
    ("v62",),
    ("k61", "v61"),
    ("early62",),
    ("early63",),
    ("k62", "rates", "other", "q62", "end"),
)
CORE = frozenset(k for group in GROUPS for k in group)
GRID = {
    f"m{m}": tuple(k for j, gr in enumerate(GROUPS) if m & (1 << j) for k in gr)
    for m in range(32)
}
SPLIT = {}
ROTATE = {"rot1": 1, "rot3": 3}
# Keep the direct writes real while rotating only the arriving displacement.
ENTRY = {f"rot{n}": n for n in (4, 8, 12, 7, 11, 15)}
MODES = {
    **GRID,
    **{k: GRID[f"m{v}"] for k, v in (ROTATE | ENTRY).items()},
    "undo": GRID["m31"],
}
ARMS = (*BASE, *(f"{k}.{arm}" for k in MODES for arm in BASE))
FOCUS = (1, 3, 4, 8, 12, 7, 11, 15, 23, 27)
EDITS = (
    (3, 1),
    (3, 2),
    (7, 3),
    (11, 3),
    (15, 7),
    (15, 11),
    (15, 12),
    (11, 7),
    (7, 11),
    (27, 23),
    (23, 27),
    (31, 27),
    (31, 23),
)
CALLS = tuple(
    len(ROWS)
    * (3 + 3 * int(i >= 34) + 4 * int(i in LEVELS) + 4 * len(MODES) * int(i >= 36))
    for i in range(40)
)
PLAN = {
    "previous": lab_plan.digest(prev.PLAN),
    "seed": SEED,
    "draws": DRAWS,
    "family": FAMILY,
    "rows": ROWS,
    "calls": CALLS,
    "arms": ARMS,
    "edges": MODES,
    "sha": SHA,
    "focus": FOCUS,
    "rot": ROTATE,
    "entry": ENTRY,
    "increments": EDITS,
    "806": "192 previously unused six-letter sets disjoint through 801. Repeat the layer 34 row 61 transplant under both row 58 backgrounds. Score both contexts and both rivals. Exchange row 62 or row 63 at entrance 36, or both. Cross them with lag V62, own KV61, and all remaining routes. Keep both directions and all 32 combinations.",
    "807": "For each of masks 4,8,12,7,11,15 rotate only switched entry differences by 90 degrees per consecutive channel pair in FP64, then cast. Keep V62 and KV61 real in 7/11/15. For 1,3 rotate the corresponding direct filtered displacement. Check the lengths before and after casting. Entry alone, direct alone and joint hypotheses are separate. Replay all layers after undo, endpoints, complementary suffixes and permutation exactly.",
    "808": "For each focus require score recovery R>.5, complementary R<.5 and lower squared error than the complement and any paired rotation. Require both directions and reversal T>.5, all eight cells. Test all listed ordered increments separately, with complementary deletions 31 vs 27 or 23. Compare 11 vs 7 and 27 vs 23 in both directions to test which entry matters more in two backgrounds. A positive increment is not proof of sufficiency.",
    "809": "Report changes in correct answers, unique flips, extras and ties per assignment. Require a nonempty set of flips, no missing strict changes in either direction and no extras for exact transfer. For choice superiority compare both-direction matches minus any extra per set against a rotated control, and 11 vs 7 and 27 vs 23 both ways. Include gains and losses. No choice-specific claim from scores.",
    "810": "Require eligible low and high endpoints as in 796. Aggregate paired error and choice differences by unordered list before one-sided exact nonzero sign tests at .025/4096 with positive mean in both 96-set groups. Use 10000 stratified paired resamples. Require all cells. Complete switching and exact restoration are implementation checks, not a claim of storage.",
}


def used():
    reserve, extra, exclude = prev.used()
    exclude.update(frozenset(q) for s in prev.stems() for q in prev.panels(s))
    return reserve, extra, exclude


@lru_cache(maxsize=1)
def stems():
    reserve, extra, exclude = used()

    def fresh(s):
        layouts = w.diction.prev.variants(s)
        a = layouts[0], layouts[2]
        return (
            ()
            if any(
                frozenset(q) in exclude or set(w.orig.LETTERS).intersection(q)
                for row in a
                for q in row
            )
            else a
        )

    return reserve.reserve(SEED, extra, layouts=fresh, expected=2)


class Panel(w.Panel):
    def words(self, i):
        b, c, _, _ = self.indices(i)
        return [w.diction.prev.variants(s)[c] for s in stems()[96 * b : 96 * (b + 1)]]


def encode(tok, job):
    encoded = [Panel(c).encode(tok, job) for c in (0, 1)]
    seq = [encoded[c][n] for c, n in ROWS]
    check(
        len(seq) == 32
        and all(
            len(row) == 64 and all(len(a) == 64 and a[31] == 38175 for a in row)
            for row in seq
        ),
        "panel",
    )
    return seq


@lru_cache(maxsize=1)
def spec():
    parent = prev.spec()
    check(
        parent == json.loads((ROOT / "pivot-readstage-inputs.json").read_bytes()),
        "prior",
    )
    return {
        "index": parent["index"],
        "previous": lab_plan.digest(parent),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    with (ROOT / "pivot-entrysplit-inputs.json").open("x") as f:
        print(json.dumps(spec(), indent=2), file=f)
