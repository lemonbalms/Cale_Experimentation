"""Does the learned output map read the independently estimated choice direction?"""

from experiments.cale import causal_readout as earlier
from experiments.cale import lab_plan, preflight

project = earlier.prior.project
NAME = "column-40"
SEED = 280081
weight = earlier.weight
FORMS = earlier.FORMS
ARMS = (
    "base",
    "noop",
    "cut",
    "digits",
    "elsewhere",
    "roll",
    "random",
    "second",
    "near",
    "boost",
    "restore",
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "basis": project.LOCK,
    "arms": list(ARMS),
    "design": "48 disjoint lists, slot and letter permutations. One common direction u, normalized sum of two unit training axes. No per-item donor, language or answer used to edit the model. Use original BF16 projection width 4096 at layer 21. On its final 256 columns D, subtract D u u^T at all positions. Also add it. Save the actual cast subtraction separately and reload from disk to restore the cut columns. Preserve source weights. Require exact restored weight, projected outputs and scores.",
    "controls": "Within these columns subtract each of two independently seeded random orthogonal-direction components at matched Frobenius norm. Match the same intervention on columns of heads 28 and 29. Shift the removed rank-one component by one input coordinate inside each head and match the norm of the resulting change to the deletion. Require all four relative errors <1% after casting. Shift is a structured perturbation, not a null.",
    "mediation": "Use the globally edited projection output at only the four last digits of displayed choices or only elsewhere, verify exact recombination. No gold slot used. Separately test contribution to score at these sites by requiring positive digit-only and full-minus-elsewhere contrasts. Compare boost descriptively.",
    "criteria": "Native criteria as project-37. Per language require cut effect positive, cut above per-item maximum absolute effect of random, second, near, and net accuracy loss positive. Report each criterion separately. All tests require 10000 template-stratified paired lists with 95% lower above zero and positive rank, template and layout means as factor-31. Require both languages. This tests dependence on the learned projection, not exclusive parameter storage or task specificity.",
}


def rows():
    return earlier.fresh(SEED, earlier.SEED)


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest([data, [project.fit.factor.render(r) for r in data]])
    }
