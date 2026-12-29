"""Cross both edit signs with both origins, then exchange the preceding question."""

from experiments.cale import causal_crosscue as prior

NAME = "polarity-96"
SEED = 280146
BATCH = 8
weight = prior.weight
project = prior.project
SIGNS = ("plus", "minus")
CONTROLS = tuple(key + "_" + tag for key in (*SIGNS, "prefix") for tag in ("a", "b"))
ARMS = (
    "base",
    "noop",
    *SIGNS,
    *CONTROLS[:4],
    "prefix",
    *(b + "_" + s for b in ("prefix", "prefix_a", "prefix_b") for s in SIGNS),
)
RULES = {k: prior.RULES[k] for k in ("model", "fit", "basis")} | {
    "seed": SEED,
    "tokens": prior.fit.HASHES[SEED],
    "arms": list(ARMS),
    "question": "Follow-up to crosscue-92. Is the difference between rank-matched L1 and answer-matched L4 responses due to origin (particle in the receiving text), polarity (add vs subtract), or both? R1 raw + and - entire frozen vector at L19 list+options on BOTH particles in all four recipients. No filtering. Use 257 and 911 hidden rotations within sites matched after BF16 to <3% per input.",
    "decomposition": "Within each list and ending use D = physical last-minus-first at L1 minus the same at L4. For each origin i=0 에서 or 1 부터, compute G_i=D(plus)-D(base), H_i=D(base)-D(minus), C_i=(G_i+H_i)/2 and K_i=(G_i-H_i)/2. The old diagonal G0-H1 equals the context term C0-C1 plus the polarity term K0+K1. These finite differences do not establish linearity. Keep all individual endpoints, including non-endpoint wins and ties.",
    "location": "Cross the identical plus/minus with an L19 question exchange between the two particles for the same question. Replace only tokens [26, list start), leaving list, choices and trailing instructions outside. Reinsert original prefix into exchanged states to get noop, check exact restoration. Compare to two matched rotations of the prefix change alone applied identically to both signs. Test the change in central context effect and separately its reversal. This is conditional transport across a block, not evidence for a particular weight or token.",
    "tests": "Two separate panels of 24, within-list paired stratified bootstrap 10000 resamples, 98.75% two-sided (four claims), lower bound and both panel means positive in both endings and cohorts. Prerequisite diagonal: G0 positive and -H1 positive, both above the absolute changes of both vector rotations. (1) context and (2) polarity individually positive above both corresponding absolute control terms conditional on diagonal. (3) Given context, loss of context under prefix swap must exceed zero and both absolute losses from prefix rotations. (4) Additionally negative swapped context to establish reversal. No comparison by nonsignificance. Report all values on misses. No accuracy or same-list switch claim based on score tests.",
}


def rows():
    return prior.fit.fresh(SEED)


def contract():
    return prior.fit.prior.screen.design.seal(rows(), RULES)
