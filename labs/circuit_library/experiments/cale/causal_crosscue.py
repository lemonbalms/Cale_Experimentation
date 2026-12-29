"""Cross the source of a fixed L19 mean change with its receiving question."""

from experiments.cale import causal_gridfit as fit
from experiments.cale import causal_gridfit_report as basis

NAME = "crosscue-92"
SEED = 280141
weight = fit.weight
project = fit.project
BATCH = 4
DIGEST = "b449edc22faad61331ba43ffa8327fe098d0cdf5ee7fbd2e7c02b04cdf248440"
SCALES = ("raw", "equal")
EDITS = tuple(s + "_" + k for s in SCALES for k in fit.KEYS)
CONTROLS = tuple(a + "_" + c for a in EDITS for c in ("a", "b"))
ARMS = ("base", "noop", *EDITS, *CONTROLS)
RULES = {
    "model": fit.RULES["model"],
    "seed": SEED,
    "tokens": fit.HASHES[SEED],
    "fit": basis.FROZEN,
    "basis": DIGEST,
    "arms": list(ARMS),
    "design": "Frozen existing input hashing. Two panels of 24 distinct option layouts, two endings, two particles, all R1 R4 L1 L4 receivers. At L19 list+options add each independent 부터-minus-에서 donor mean to 에서 and subtract it from 부터. Never use receiver rank or labels to orient an edit. Raw and equal RMS norms, plus two controls per edit rotating hidden coordinates within tokens by 257 and 911, post-BF16 realized edit norms within 3%. No correctness filtering. Record all strict top A-D choices and ties.",
    "orientation": "Report all shifts on a fixed physical axis last minus first logits, always normalizing sign to vector addition (reverse for 부터 subtraction). Within a donor comparison multiply by + for R1,L4 or - for L1,R4 so positive means movement toward the donor's correct endpoint; never align by receiver. Report native 부터 minus 에서 on the same physical axis. R1 is primary from the replicated right-first effect in 89/90. Other three donors use the same predeclared criteria. Interpret a donor only if its own natural contrast, own movement, and own movement above both absolute controls pass.",
    "predict": "Exclude self from cross-target comparisons. Same rank predicts a larger donor-oriented change at the receiver with matching written rank (other side) than on both the matching-answer and remaining receivers. Same answer predicts the reverse winner (other side and rank). Same side is an explicit alternative. Require that the winning cross effect beats zero and BOTH absolute rotations. Separately test uniform directional bias: all four positive above both rotations and every paired receiver difference within +/-1 logit by both confidence bounds and both panels. No classification by failure to reject.",
    "analysis": "Each candidate requires both panel means and paired stratified 10000-draw bootstrap lower limits positive for every listed inequality. 99.6875% two-sided intervals (16 donor x hypothesis combinations), all four receivers as needed, two normalization schemes, both endings and both signs. Require both experiments independently, no pooling. Report passing cell counts when full gates miss. Recheck suffix-83 right behavior at 97.5% separately. Report no mechanism for failing conditions.",
    "strict": "On each receiver count same-list natural signed endpoint swaps: 에서 initially on opposite of donor truth, 부터 on its target. Each edit must make both receivers exchange, each of its four rotation outcomes must preserve baseline. Strict top only. Intersect across raw/equal and both endings per receiver, require at least one item in each panel for item-level reproducibility on both cohorts. Include all 48 as denominator.",
    "next": "Independently of success, test an isolated factorial component from the four means on separate inputs. R1 primary. Compare a component with the other components, transfer only induced L23 options+tail changes, cut them, replay exactly. No inference of storage without a weight intervention.",
}


def rows():
    return fit.fresh(SEED)


def contract():
    return fit.prior.screen.design.seal(rows(), RULES)
