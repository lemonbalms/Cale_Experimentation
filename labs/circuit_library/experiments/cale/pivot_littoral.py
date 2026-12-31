"""Preregister nested boundary, punctuation and instruction edits on unseen stems."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_strait as last
from experiments.cale.causal_stats import check

ROOT, variants, position = last.ROOT, last.variants, last.position
FRAMES, LABELS, CODES = last.FRAMES, last.LABELS, last.CODES
SEED = 778658
CELLS, HEADS, READS = last.CELLS, last.HEADS, last.READS
DRAWS, FAMILY, STAGES = last.DRAWS, last.FAMILY, last.STAGES
indices, arm, PANELS = last.indices, last.arm, last.PANELS

GROUPS = ("intro", "sep", "border")
MATCHED = ("close", "start", "speaker")
SUBSETS = {
    "active": tuple(i for i in last.SITES["rest"] if i > 23),
    "intro": tuple(range(24, 40)),
    "sep": tuple(i for i in range(41, 55) if i % 3 != 1),
    "border": tuple(range(56, 64)),
    "close": (56, 57),
    "start": (58, 59),
    "speaker": (60, 61),
    "tail": (62, 63),
    "prev": (62,),
    "last": (63,),
}
REGIONS = tuple(SUBSETS)
ALL, BINARY, MODES = last.ALL, last.BINARY, last.MODES
SITES = {
    "none": (),
    "all": ALL,
    **SUBSETS,
    **{"no_" + s: tuple(i for i in ALL if i not in v) for s, v in SUBSETS.items()},
}
PAIRS = tuple(
    dict.fromkeys(
        [
            *((s, t) for s in SITES for t in BINARY),
            *((s, t) for s in BINARY for t in SITES),
            *((s, s) for s in SITES),
            *((s, t) for s in GROUPS for t in GROUPS),
        ]
    )
)
CORNERS = tuple(
    (q, g, k, v)
    for g in (0, 1)
    for k, v in PAIRS
    for q in (0, 1)
    if not g or (k in BINARY and v in BINARY)
)
NAMES = tuple(dict.fromkeys(arm(h, *args) for h in HEADS for args in CORNERS))
REFERENCES = {"border": ("intro", "sep"), "tail": MATCHED, "last": ("prev",)}
PARENTS = {
    "active": "whole",
    "border": "active",
    "tail": "border",
    "last": "tail",
    "prev": "tail",
}
CONTRASTS = (
    *REGIONS,
    *("peer." + s for s in REGIONS),
    *("half." + s for s in PARENTS),
    *(f"over.{s}.{r}" for s, refs in REFERENCES.items() for r in refs),
)
COMPARE = (
    "whole",
    "flip",
    "gate",
    "gateFlip",
    "peer",
    "peerGate",
    *(
        f"{role}.{change}.{name}"
        for role in MODES
        for change in ("put", "back")
        for name in CONTRASTS
    ),
)
TAILS = 48 * len(HEADS) * len(STAGES) * len(COMPARE) * 2
PLAN = {
    "study": 658,
    "seed": SEED,
    "prior": lab_plan.digest(last.PLAN),
    "templates": FRAMES,
    "heads": HEADS,
    "sites": SITES,
    "corners": CORNERS,
    "stages": STAGES,
    "contrasts": COMPARE,
    "tails": TAILS,
    "family": FAMILY,
    "draws": DRAWS,
    "parents": PARENTS,
    "controls": REFERENCES,
    "658": "Two disjoint blocks of 96 new stems, no letter sets shared with the reserved history through 653. Same prompts, layouts, 64-token alignment and sole-win eligibility as 653. Primary BX/XB, replicate XY/YX, check equal-end BB/XX. Head 7 primary, 6 sibling. No site selection.",
    "659": "Snapshot both questions and verify equal BF16 bits at positions 0-22 in the input and shared raw K,V. Compute per-position change counts separately on the 256 coordinates used by heads 6 and 7. Require identical splices for 34 and 57 positions in both directions and complements before reusing the same score. Preserve the original indexer. Require 653 gate reconstruction, exact natural endpoints, permutation, suffix prefix and unhooked vocabulary recovery.",
    "660": "At each fixed G, require the 653 I sign reversal and positive J test, both gates. Native G for location. K site uses J(s,all), V uses J(all,s), joint uses J(s,s). Restoration is total J minus complementary J. Require both positive tests per site. Compare all roles to head sibling. Cross-products of three disjoint groups descriptive. Pre/post local diagnostics, final with original MLP write fixed and final with live MLP. Only live is primary.",
    "661": "Primary prediction is joint border (56-63) dominance. Require reversal, positive active and border, active above half total, border above half active and above both intro and sep, for both insertion and restoration. Separate roles for K and V. Tail (62,63) localization also requires border dominance, positive tail, over half border and above all three adjacent two-token pairs. Single last-token specificity also requires positive last, over half tail and above prev. Evaluate sibling and opposite contrasts even after a failed gate. No claim of necessity.",
    "662": "Both native questions >=80/96 sole wins and >=17/24 with positive mean gap per quarter. Each directional contrast requires positive mean, positive net wins per quarter and exact sign p<0.025/524288 excluding ties. Require 16/16 in each unequal panel separately, no exclusions. Report both directions, flip prevalence, same-item overlap, paired recoveries and new losses under QKV swap and site undo. Resample whole stem families 10000 times within blocks. Report negative results and restore controls separately.",
}


@lru_cache(maxsize=1)
def stems():
    return last.reserve(SEED, last.stems())


@lru_cache(maxsize=CELLS)
def words(i):
    block, c, _, _ = indices(i)
    return [variants(s)[c] for s in stems()[96 * block : 96 * (block + 1)]]


def rival(i):
    b, c, _, q = indices(i)
    return [
        [
            w[5 * (1 - q)] if c not in (1, 4) else ("B" if z else s[4])
            for z, w in enumerate(row)
        ]
        for row, s in zip(words(i), stems()[96 * b : 96 * (b + 1)], strict=True)
    ]


def encode(tok, job):
    return last.encode(tok, job, cohort=words)


@lru_cache(maxsize=1)
def spec():
    v = last.spec()
    check(
        v == json.loads((ROOT / "pivot-strait-inputs.json").read_bytes())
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
