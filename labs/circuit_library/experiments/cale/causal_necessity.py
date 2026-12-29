"""Does taking away endpoint contrast prevent a joint swap from changing both answers?"""

from experiments.cale import causal_combined as prior
from experiments.cale import causal_conduit as design
from experiments.cale import preflight

NAME = "necessity-70"
SEED = 280115
weight = prior.weight
project = prior.project
PARTS = ("opposite", "common", "other", "digits", "surround")
OPS = ("put", "hold", "noise", "sham", "alt", "dummy")
ARMS = (
    *design.REFERENCE,
    "replay",
    *(op + "_" + k for k in PARTS for op in OPS),
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "heads": weight.LOCK,
    "arms": list(ARMS),
    "reference": prior.RULES["reference"],
    "design": "Exchange only L19 list + choices (43 tokens) as combined-69. At L23 extract its induced choice-row changes. Opposite, common, other as contrast-67. Also split opposite across two printed digits per option vs other four token roles. Inject one component on clean and remove one from the complete L19 swap, keeping ALL non-choice positions of the swap for removal. Replay the measured BF16 edit backwards on its actual held state. Require all five restored states equal send, propagate the first explicitly through the model and require identical A-D scores. Two alternative matched rotations at offsets 257 and 911, after BF16, within 3% for both put and removal.",
    "primary": "For each of five components separately, test signed logit movement on injection, loss on removal and both minus the larger absolute shift from either matched control per input. Both insertion and removal required for full support. Also report removal alone as conditional evidence. Require all four cells (direction x ending), means in both panels and paired 99% lower bound positive, 10000 stratified list draws. No selection by answer. Require reference.",
    "behavior": "Per ending and list, strict dual switch requires mirror to target in original AND target to mirror in omission. Ties fail. First require full send exceeds its own rotation in each ending at paired 95% and positive means per panel. For each component compare frequency of strict dual switches under send, sham and dummy separately against removal (no conditioning on post-treatment outcomes). Require each positive at paired 99% and both panels for both endings, plus removal logit evidence. Report switch gains vs losses as counts. Do not infer storage or universal necessity.",
}


def rows():
    return design.fresh(SEED, "necessity")


def contract():
    return design.seal(rows(), RULES)
