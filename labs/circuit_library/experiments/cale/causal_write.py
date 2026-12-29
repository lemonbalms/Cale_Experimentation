"""Identify what the prefix transmits through the gated delta rule at layer 21."""

from functools import cache

from experiments.cale import causal_difficulty as difficulty
from experiments.cale import causal_gate as gate
from experiments.cale import causal_weight as weight
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "write-12"
SEED = 280051
PARTS = ("prefix", "spill", "q", "qkvgb", "kvgb", "k", "v", "g", "b", "gb", "kv", "kgb")
ARMS = (
    "base",
    "question",
    "ignored",
    *(f"{v}-{site}" for v in ("hold", "send") for site in PARTS),
    "noop",
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "arms": list(ARMS),
    "source": "Fresh 48 lists with paired document and ordinal changes. After cut 19 exchange the question region. Layer 21 only, restrict outgoing effects to selected four value heads from first answer option value through readout. Hold and send.",
    "parts": "Prefix changes all prefix inputs before causal convolution. Spill changes the same but restores all prefix inputs to the gated delta rule, leaving only convolution transport across boundary. Remaining arms exchange only the indicated prefix arguments at the gated delta rule AFTER convolution. q query, k key, v value, g log decay and b sigmoid update. Receiver arguments untouched. Verify q has zero effect and qkvgb equals kvgb on receivers. Require pre-convolution prefix to reconstruct all five donor scan arguments before boundary.",
    "state": "Require original positive preference. Both directions and both panels positive for kvgb, each panel at least half prefix. Paired lower 95% bound >0 for kvgb minus absolute ignored ID shift and kvgb minus absolute spill effect. Both languages, hold and send. 10000 stratified paired-list draws.",
    "value": "Conditional on state test, test V as primary content carrier. Both directions and panels positive, each panel at least half kvgb. Lower paired bound >0 for V minus absolute ignored ID shift and V minus absolute KGB. Remaining contrasts descriptive; do not assign information to weights.",
}


@cache
def previous_lists():
    # Cache only immutable keys, never questions that a later trial relabels.
    prior = difficulty.build() + gate.rows() + weight.items()
    for seed in range(280038, 280048):
        prior.extend(weight.order.items(seed))
    return frozenset(tuple(sorted(r["options"])) for r in prior)


@cache
def reserved(seed):
    """Keep every earlier draw excluded, including ones from rejected seeds."""
    return frozenset(tuple(sorted(row[-1])) for row in weight.order.draws(seed))


def fresh(seed, *earlier):
    data = weight.heads.rows("test", seed=seed)
    keys = {tuple(sorted(r["options"])) for r in data}
    check(len(keys) == 48 and keys.isdisjoint(previous_lists()), "reused lists")
    for other in earlier:
        check(
            keys.isdisjoint(reserved(other)),
            "overlap with previous state experiment",
        )
    return data


def rows():
    return fresh(SEED)


def contract():
    return RULES | {"rows": lab_plan.digest(rows())}
