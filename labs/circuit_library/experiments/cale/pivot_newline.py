"""Freeze joint and separate newline edits before measuring the held-out lists."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_littoral as last
from experiments.cale import pivot_littoral_lines as lines
from experiments.cale.causal_stats import check

ROOT, variants, position = last.ROOT, last.variants, last.position
FRAMES, LABELS, CODES = last.FRAMES, last.LABELS, last.CODES
SEED = 778664
CELLS, HEADS, READS = last.CELLS, last.HEADS, last.READS
DRAWS, FAMILY, STAGES = last.DRAWS, last.FAMILY, last.STAGES
indices, arm, PANELS = last.indices, last.arm, last.PANELS

GROUPS = ("user", "assistant")
MATCHED = ("early", "markers")
SUBSETS = {
    "active": last.SUBSETS["active"],
    "border": last.SUBSETS["border"],
    "late": (58, 61),
    "early": (34, 38),
    "markers": (59, 60),
    "user": (58,),
    "assistant": (61,),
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
REFERENCES = {"late": MATCHED}
PARENTS = {"active": "whole", "border": "active", "late": "whole"}
EXTRA = ("vsUser", "vsAssistant", "userLead", "nonadditive", "residual")
CONTRASTS = (
    *REGIONS,
    *EXTRA,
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
PAIRED = (
    "listRank",
    "sequenceRank",
    "crossover",
    "weakerThanFirst",
    "weakerThanSequence",
)
PAIR_TAILS = 3 * 2 * 2 * len(HEADS) * len(STAGES) * len(PAIRED) * 2
PLAN = {
    "study": 664,
    "seed": SEED,
    "prior": lab_plan.digest(last.PLAN),
    "templates": FRAMES,
    "heads": HEADS,
    "sites": SITES,
    "corners": CORNERS,
    "stages": STAGES,
    "contrasts": COMPARE,
    "tails": TAILS,
    "paired": PAIRED,
    "pairTails": PAIR_TAILS,
    "family": FAMILY,
    "draws": DRAWS,
    "parents": PARENTS,
    "controls": REFERENCES,
    "664": "Freeze 192 unseen stems (2 blocks of 96) excluding all reserved sets through 658. Keep all original 64-token templates and placements, questions differ only at 23. Check ID 198 at 34,38,58,61. BX/XB primary, XY/YX transfer, BB/XX negative. Head 7 primary, 6 sibling. No site selection.",
    "665": "Replay all 653 endpoint, Q and gate, projection, vocabulary, permutation and restoration checks plus the 658 prefix and KV isolation checks. Intervene jointly at 58,61 in the same pass. Compare 34,38 and 59,60 plus separate 58 and 61. Same recipient indexer and residual. Pre/post projections and MLP-fixed suffix diagnostics. Live MLP suffix with full vocabulary is primary.",
    "666": "Use 653 J, both gates for whole reversal, native G for sites. Primary predicted source: V at late pair given full K. Secondary K given full V, and both restricted together. Confirmation requires both-gate reversal, active insertion/restoration positive and over half whole, late insertion/restoration positive, over half whole and above both count-matched controls. Stronger conjunction requires beating each singleton too. Compare sibling separately. Report J(late)-sum of singleton effects, J(whole)-J(late), and four singleton K by V assignments. Compare observed V-pair J with earlier additive prediction per item. Do not infer final behavior from a local stage.",
    "667": "Predict V insertion user minus assistant positive for list/state, negative for sequence/print, both questions. At fixed panel, block and placement, average questions within item for each oriented rank. Crossover is sum of oriented ranks. For joint border restoration minus half active restoration, predict smaller for list/state last than list/state first and than sequence/print last. Pair all four cells by stem, require all four eligible. Evaluate all stages and heads. Primary rank replication at post and independent test at live. Weakening prediction at live. All four block/placement cells required separately in BX/XB and XY/YX. Report cue-wise sign tests too.",
    "668": "Trace sole top-1 losses, gains, same-item recovery, fresh losses and recovery also lost by isolated insertion under QKV swap and undo with native gate. No claim of necessity or recovery from average interaction. Report native and intervention score margins separately. Include same-end controls.",
    "669": "Both questions >=80/96 sole wins, >=17/24 with positive mean margin each quarter. Each direction: exact sign p<0.025/524288 excluding ties, positive mean and each quarter net positive. Require all 16 individual conditions per unequal panel, no drops. Both signs, all roles, local stages and paired comparisons counted. Bootstrap 10000 whole stems within blocks, resample derived prompts together. Never refit on this set.",
}


@lru_cache(maxsize=1)
def stems():
    return last.last.reserve(SEED, last.last.stems() + last.stems())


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
    lines.verify_tokens(tok)
    return last.last.encode(tok, job, cohort=words)


@lru_cache(maxsize=1)
def spec():
    v = last.spec()
    check(
        v == json.loads((ROOT / "pivot-littoral-inputs.json").read_bytes())
        and TAILS + PAIR_TAILS <= FAMILY,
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
