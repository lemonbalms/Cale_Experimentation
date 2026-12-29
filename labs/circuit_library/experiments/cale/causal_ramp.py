"""A graded intervention at L38 and a paired test at identical terminal state."""

from itertools import pairwise

from experiments.cale import causal_arrival as earlier
from experiments.cale import lab_plan
from experiments.cale import paired_phrases as prompts
from experiments.cale.causal_stats import check

NAME = "ramp-129"
SEED = 280189
FRAMES = earlier.FRAMES
BATCH = earlier.BATCH
FIRST = earlier.FIRST
SITES = earlier.SITES
ROT = earlier.ROT
LEVELS = (25, 50, 100)
FORWARD = ("via", "all") + tuple("last" + str(n) for n in LEVELS)
BACK = tuple("cut" + str(n) for n in LEVELS)
DIRECT = ("prefix", "unprefix")
EDITS = FORWARD + BACK + DIRECT
STEPS = {
    tag + str(hi) + "_vs_" + str(lo): (tag + str(hi), tag + str(lo))
    for lo, hi in pairwise(LEVELS)
    for tag in ("last", "cut")
}
TESTS = FORWARD + BACK + tuple(STEPS) + ("context",)
MULTIPLICITY = 4 * len(TESTS) + 8
MIDDLE = earlier.arms(21)
ARMS = (
    MIDDLE
    + ("reset", "open")
    + tuple(
        k + suffix
        for k in EDITS[2:]
        for suffix in (("_rot1", "_rot2") if k in DIRECT else ("", "_rot1", "_rot2"))
    )
)
FINGERPRINTS = {
    280189: (
        "56b080019f239948a732d667f18dcb060d61cafb5025f4a4ca60f5a1fc8c4141",
        "7089fd6c966ba45fc12d7a820c790e143229956f8d9025d8f66c1182156dc4af",
    ),
    280192: (
        "e80e7dcdd940106ee1a7de137ec25cf5fe7a8b85cfc4f3d9dfa13530885eed8e",
        "7318a916dc8651f07da10c44f66f55eb0a94e0c4ffb5368b254ff9bc7c13b31e",
    ),
}
RULES = {
    "seed": SEED,
    "model": earlier.RULES["model"],
    "frames": list(FRAMES),
    "batch": BATCH,
    "early": list(FIRST),
    "middle": list(MIDDLE),
    "arms": list(ARMS),
    "levels": [0, *LEVELS],
    "steps": {k: list(v) for k, v in STEPS.items()},
    "tests": list(TESTS),
    "multiplicity": MULTIPLICITY,
    "intervention": "No filtering. Independent seeds 280189 and 280192. Repeat L19 joint list/option and L21 V-only option transmission. At post-L38 take an independent convex mixture at just the final token from base toward V (last) or V toward base (cut). Weights 0, .25, .5, 1, accumulated in float64 and rounded once to BF16. Zero is the original start, explicitly checked. Full transplants reversed for reset/open. Require exact midpoint equality, unaltered prefix at L38 and L39, exact replay and restoration through all four logits. Report achieved norm ratio and cosine. Stop on zero displacement or >5% relative norm deviation.",
    "controls": "Two signed coordinate permutations of each realized change from its actual start preserving BF16 displacement norm at every edited token within 1e-9. Check zero-dose controls identical. At 50% fix the common last state, change exactly the preceding 36 tokens (base context to V context and reverse). Compare cut50 against last50, using two matched context controls from each start. Same magnitude is not orthogonality. Report cosines and fraction fixed.",
    "endpoints": "For each phrase: baseline 부터 minus 에서 positive, last minus first logit gap and signed choice (+1 last,-1 first,0 other/tie). For 에서 take last minus base, via minus cut, and cut50 minus last50 respectively. For 부터 negate. Fixed seed 291953 with 100000 paired stratified resamples in 24+24, positive panel means and lower .025/60 quantile rounded to ten decimals. No reselection.",
    "tests_detail": "For each of two frames evaluate 13 comparisons on each of gap and signed choice. Require both endings and both suffixes, both 24-list panels, positive baseline and effects unadjusted and after subtracting each absolute matched-control shift. Same-direction step effects subtract absolute difference between the paired control effects. 100000 paired stratified draws, tail .025/60. Include four extra tests per frame for control susceptibility at full dose. All 48 lists retained.",
    "decision": "Repeat arrival decision at each level. All and V must pass. Require strict first/last exchange for last and strict V followed by both original answers for cut with controls preserving starting choices across both endings and particles per list. Require a shared strict V/last/cut list in each panel for mediation. Separately record intersection with all. Partial success cannot rescue failed full-dose mediation. Require both steps in both directions for monotone increases. For context transmission at a common midpoint require strict all and V, context gap and choice gates and a strict V list in each panel where last50 retains both native answers and cut50 retains both V answers with all four context controls preserving their starts on both endings. No attribution to a particular weight.",
    "sensitivity": "For each starting state and each full-dose rotation separately, test whether choice changes co-occur with smaller initial top-two gaps. Define change as any transition among the four winners and tie. Statistic is negative within-cell population covariance of starting gap and indicator of change averaged equally over ending x particle. Recenter in every resample. Positive in each panel and lower bound above zero for both controls and both studies for association. No implication of causality. Also report transitions, control effects and starting gaps at every dose and frame. A result never pools failures across studies.",
}


def rows():
    return prompts.make(SEED, FRAMES)


def contract_for(data, rules):
    text, ids = FINGERPRINTS[rules["seed"]]
    check(lab_plan.digest([prompts.render(r) for r in data]) == text, "prompt drift")
    return rules | {"rows": lab_plan.digest(data), "input_ids": ids, "sites": SITES}


def contract():
    return contract_for(rows(), RULES)
