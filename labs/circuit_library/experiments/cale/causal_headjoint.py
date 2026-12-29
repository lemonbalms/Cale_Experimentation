"""L18 single, complementary and joint edits crossed with a clean L19 MoE write."""

from experiments.cale import causal_writeredit as parent

NAME = "headjoint-110"
SEED = 280164
BATCH = 4
prior = parent.prior
weight = parent.weight
project = parent.project
PARENTS = {
    "axispart-108": "8eac27e278908e7f7b3ba9b656fa9fc73d0446e188710b1f6ebfb08f2325a225",
    "axischeck-109": "dd95e43da1bc4a0a4e2c6926be8cb0dd2bbb7548f6e16b5da1a88f6b1a47bbfd",
}
BLOCKS = ("one", "three", "four")
SETS = ("target", "ctrl1", "ctrl2")
HEADS = {"target": [24, 9, 1, 18], "ctrl1": [12, 3, 8, 28], "ctrl2": [16, 2, 22, 14]}
NAMES = tuple(g + "_" + s for g in BLOCKS for s in SETS)
EARLY = ("base", "noop", "restore", *NAMES)
ARMS = (
    EARLY
    + tuple("fixed_" + k for k in NAMES)
    + tuple(f"{c}_{g}" for g in BLOCKS for c in ("rot1", "rot2", "replay"))
)


def ids(k):
    g, s = k.split("_")
    return HEADS[s][{"one": slice(1), "three": slice(1, None), "four": slice(None)}[g]]


RULES = {k: parent.RULES[k] for k in ("model", "fit", "basis")} | {
    "parents": PARENTS,
    "seed": SEED,
    "tokens": prior.fit.HASHES[SEED],
    "arms": list(ARMS),
    "heads": HEADS,
    "condition": "Only run if no L19 decomposition meets the full logit criterion in both previous cohorts. Select top four L18 heads by originscan-104 minimum (R1, specificity, both panels and endings), verify same set on origincheck-105. Exploratory reuse of scan records, no re-selection on scored trials. Compare 24 alone, the remaining top three, all four. Keep the original single controls. For each additional triple in turn choose the disjoint triple with smallest maximum relative per-head norm discrepancy over all permutations among triples with total Frobenius norm difference <1%, then smallest total discrepancy then lexicographic order. All three group norms within 1%, no changes to the source weights.",
    "design": "In independent passes zero the selected columns of a temporary L18 output matrix at every token. Reinsert saved columns and verify original hidden states and final A-D scores. At L19 keep edited incoming state and replace only the actual, gated MoE addition across all four streams at 43 list+choice tokens by the clean addition. Recompute BF16 addition. Also reinsert actual additions and verify exact downstream replay. For targets use two conditional channel rotations of the realized clamp with exact per-token norm matching as in axispart-108. Include all sites and all inputs. Measure pre-MoE and post-MoE contrast along mu and final scores and signed winners.",
    "tests": "Per list and ending, R1 last-first physical logit gap, signed winner (last=1 first=-1 other or tie=0), L19 normalized projection onto mu, each measured as 부터 minus 에서. Require positive native reference. Natural loss=base minus edited. Compensation=fixed loss minus natural loss; amplification=opposite. Require positive effect exceeding absolute effects of both corresponding matched group controls, and for compensation or amplification also both absolute matched rotation effects. Compensation requires positive fixed loss versus both head controls, amplification positive natural loss. Compare the joint natural loss to each subset in paired tests requiring positive excess over both matched differences and a passing joint loss. Interaction=joint loss minus sum of two subset losses, assess each sign with two matched comparisons, only label positive interaction if joint also passes; do not equate null with additivity. Three readouts times 12 claims: 3 natural, 3 compensation, 3 amplification, 1 joint superiority, 2 interaction. Two-sided percentile confidence 1-0.05/36 with 10000 paired stratified resamples across two 24-list panels. Positive lower limits and both panel means required for every test, both endings and both cohorts separately. Report other three receivers, each suffix and A-D positions descriptively. No claim for any individual expert or for a unique storage site.",
}


def rows():
    return prior.fit.fresh(SEED)


def contract():
    return prior.fit.prior.screen.design.seal(rows(), RULES)
