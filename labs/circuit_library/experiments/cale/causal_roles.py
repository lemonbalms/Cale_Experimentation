"""Do opposite roles at two choice positions use a shared signed direction?"""

from experiments.cale import causal_cascade as cascade
from experiments.cale import causal_factor as factor
from experiments.cale import causal_letter as letter
from experiments.cale import causal_relay as relay
from experiments.cale import lab_plan, preflight

NAME = "roles-35"
SEED = 280075
weight = factor.weight
FORMS = factor.FORMS
ARMS = (
    "base",
    "noop",
    "transfer",
    "scaled",
    "release",
    "promote",
    "restore",
    "mirror",
    "reverse",
    "scramble",
    "scramble_neg",
)
RULES = {
    "seed": SEED,
    "selection": weight.LOCK,
    "model": preflight.REVISION,
    "arms": list(ARMS),
    "design": "48 fresh lists, same printed-label and candidate slot permutations as letter-32, opposite-rank natural run at layer 21 heads 30/31. Baselines >24 correct per 96 items and positive preference in each layout. No use of correctness to select trials.",
    "roles": "Transfer the two physical final-digit vectors. For release send the vector at the receiver's correct slot only; for promote at the opposite slot only. Use answer metadata for this split only. Reassemble exactly. Require positive release and promote, total minus each positive, report nonadditivity. Measure each letter logit relative to mean of two noncandidate letters. A specialization requires positive suppression from release greater than suppression from promote AND positive gain from promote greater than gain from release. Require both roles.",
    "direction": "For mirror negate and exchange the two delta vectors, scaling each to the local original delta norm after casting. Reverse uses exchanged deltas without negation. Scramble rotates coordinates inside each 128-vector by 37, in both signs. No answer labels used to construct these interventions. Report mean cosine of the two opposite-signed local deltas. Require positive cosine, mirror, negative reverse, mirror above per-item max absolute scramble, and mirror above half full transfer for signed portability. Report each criterion even on failure.",
    "criteria": "Both conclusions require positive total and total minus absolute norm-matched intervention on the other two slots. All norm tolerances <3%. Every positive contrast requires paired-list stratified 95% lower bound and both template, both rank and each layout means positive. Both languages must pass. Use factor-31's 10000 bootstrap draws. Intervals are per comparison. No shared direction across lists implied.",
}


def rows():
    return factor.generate(
        SEED, True, factor.SEED, letter.SEED, relay.SEED, cascade.SEED
    )


def contract():
    data = rows()
    return RULES | {"rows": lab_plan.digest([data, [factor.render(r) for r in data]])}
