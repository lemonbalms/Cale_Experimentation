"""Independent head geometry, matched output displacements and joint readout tests."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_alphabet as prior
from experiments.cale import pivot_newline as last
from experiments.cale.causal_stats import check

ROOT, variants, position = last.ROOT, last.variants, last.position
FRAMES, LABELS, PANELS = last.FRAMES, last.LABELS, last.PANELS
CELLS, HEADS, READS = last.CELLS, last.HEADS, last.READS
DRAWS, FAMILY, SEED = last.DRAWS, last.FAMILY, 778673
indices, SITES = last.indices, last.SITES
CORE = prior.CORNERS
SPLIT = 12
BANDS = ("near", "far", "orthogonal")
MATCHES = {
    "alignedPeer": ("cut", "peer"),
    "alignedShift": ("cut", "shift"),
    "alignedFar": ("near", "far"),
    "alignedOrthogonal": ("cut", "orthogonal"),
}
SINGLE = (*prior.STATES, *BANDS, *MATCHES)
# (replayed heads, separately cut heads) in the original two-head residual.
JOINT = {
    "six": ((6,), ()),
    "sixOff": ((6,), (6,)),
    "both": (HEADS, ()),
    "both7": (HEADS, (7,)),
    "both6": (HEADS, (6,)),
    "bothOff": (HEADS, HEADS),
}
STATES = (*SINGLE, *JOINT)
EXTRA = tuple(
    (q, k, v)
    for q in range(2)
    for k in last.BINARY
    for v in (
        "early",
        "no_early",
        "markers",
        "no_markers",
        "user",
        "assistant",
        "no_user",
        "no_assistant",
    )
)


def arm(e, q, k, v):
    if e == "restore":
        return prior.arm(e, q, k, v)
    return f"{e}-{q}-{k}-{v}"


NAMES = tuple(arm(e, *a) for e in STATES for a in CORE) + tuple(
    arm("restore", *a) for a in EXTRA
)
EFFECTS = prior.EFFECTS
CONTRASTS = (
    *prior.TESTS,
    "matchedPeer",
    "matchedShift",
    "residual",
    "matchedResidual",
    "nearLoss",
    "nearFar",
    "matchedNearFar",
    "sixPositive",
    "sixLoss",
    "bothPositive",
    "bothAboveSeven",
    "bothAboveSix",
    "nonadditive",
    "off7",
    "off6",
    "bothOff7",
    "bothOff6",
    "jointHalf",
    "doubleCost",
)
SOURCES = ("positive", "half", "early", "markers", "user", "assistant")
TAILS = 48 * len(READS) * (len(EFFECTS) * len(CONTRASTS) + 2 * len(SOURCES)) * 2
LIMIT = 0.05
PLAN = {
    "study": 673,
    "prior": lab_plan.digest(prior.PLAN),
    "seed": SEED,
    "frames": FRAMES,
    "heads": HEADS,
    "corners": CORE,
    "controls": EXTRA,
    "names": lab_plan.digest(NAMES),
    "joint": JOINT,
    "bands": BANDS,
    "split": SPLIT,
    "matching": MATCHES,
    "tolerance": LIMIT,
    "contrasts": CONTRASTS,
    "sources": SOURCES,
    "effects": EFFECTS,
    "tails": TAILS,
    "family": FAMILY,
    "draws": DRAWS,
    "673": "Freeze 192 new stems (two blocks) disjoint through 670. Reuse 664 template, positions and paired controls. Primary BX/XB, transfer XY/YX, BB/XX equal-end. Same original weights and tokenizer. Keep the gate fixed. Primary live J(all,late) and J(all,all) minus J(all,no_late). Fixed 35 MLP, full J and original target-rival and target-best-other margins separate. Use native layer 35 projection, last token only.",
    "674": "Repeat the seven BF16 operators and all nine tests from 670. Additional site gate requires positive late V, greater than half the full J and both matched pairs in both directions. Compare singleton values separately. Do not claim full 664 replication from these conditional tests.",
    "675": "SVD of U7.T @ U6 from independent uppercase contrasts. In head 7 remove the 12 highest or 12 lowest overlap principal vectors, leave the middle one out. Also remove the 25 directions obtained by projecting U7 off U6 and reorthogonalizing. Require strict band gaps and full residual rank. These are geometric overlaps in shared KV coordinates, not identical directions or proof of shared function.",
    "676": "Match per-item, per-corner BF16 o_proj displacement norm relative to the unedited projection for that same corner, before gain. Compare cut to the directions of peer, shift and orthogonal edits. Compare near to matched far. Normalize then bisect against rounded displacements, no labels. Report extrema and fail the matched claim on any unmatched item (>5 percent), no discards. These controls are activation interventions, not fixed weights. Require cut loss plus matched peer, shift and residual contrasts to support readout specificity; require positive near loss, far>near and matched far>near for aligned preference.",
    "677": "Separately replay 6 and 7, then both simultaneously with same original gate. Cut uppercase columns of 6 alone, 7 alone or both on joint replay. Require positive single interactions and corresponding losses, joint above both singles, each single cut damaging joint and double cut worse than either with over half lost. Contrast joint vs sum, and double cost vs sum of single costs separately. On unexchanged inputs assert all unedited replays equal. For native gaps use positive single losses and double cut worse than either with over half lost. Never interpret an identical unedited baseline as a joint-versus-single interaction. Report paired strict top-1 losses, gains, repairs and newly lost answers. Do not infer a backup or a unique circuit from similar totals.",
    "678": "Exact two directions of sign test p<.025/524288, positive oriented mean and net signs in all quarters, no drops, both cues >=80/96 and >=17/24 and positive mean strict margin every quarter. Require all 16 conditions separately per unequal panel for insertion and restoration. Resample whole stems 10000 times within blocks. Reject any restoration or prompt mismatch. No refitting or inference about new phrasing from this set.",
}


@lru_cache(maxsize=1)
def stems():
    return last.last.last.reserve(
        SEED, last.last.last.stems() + last.last.stems() + last.stems()
    )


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
    last.lines.verify_tokens(tok)
    return last.last.last.encode(tok, job, cohort=words)


@lru_cache(maxsize=1)
def spec():
    v = last.spec()
    check(
        v == json.loads((ROOT / "pivot-newline-inputs.json").read_bytes())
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
