"""Does the L19 list effect depend on a rank-one component of a learned map?"""

from experiments.cale import causal_partition as previous
from experiments.cale import lab_plan, preflight

NAME = "depend-54"
SEED = 280096
weight = previous.weight
project = previous.project
WEIGHTS = ("cut", "random", "second", "near", "restore")
LOCATIONS = ("global", "digits")
ARMS = (
    "base",
    "noop",
    "send",
    "rotated",
    "via",
    "hold",
    "replay",
    *(f"{a}_{b}_{c}" for a in ("base", "send") for b in LOCATIONS for c in WEIGHTS),
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "basis": project.LOCK,
    "arms": list(ARMS),
    "design": "New 48 lists with the same two natural endings as partition-53. Same first-from-right target. Only swap post-L19 source list line, not displayed answers. Compare paired same-site norm-matched cyclic shift of delta by 257. Both directions and both endings required, with positive baseline accuracy and target-minus-mirror gains.",
    "activation": "Measure induction on the four option-final L21 H30/31 outputs along the English basis-36 axis. Separately inject only that change at the original outputs, remove that change in swapped execution, reconstruct exactly. Require positive swap, swap minus absolute shifted control, injected effect and swap minus held effect in each cell.",
    "weights": "At original L21 out_proj, D=last 256 columns, u=frozen English unit direction, remove D u u^T. Compare two independent orthogonal random directions and same direction in adjacent heads, matched Frobenius change within 1% in BF16 using column-40 matrices and control seed. Apply modified projection at all positions or just four last digits. Save exact applied difference and reload for restoration; require exact projected tensor and end scores. Source checkpoint never written.",
    "test": "Use paired list target-minus-opposite shift from base to list swap (reverse sign when receiver omits prefix). For every matrix measure shift within that same matrix. Primary global, digits secondary. Require positive reduction original shift minus cut shift, and reduction exceeding max absolute reduction of 3 matched controls on each item BEFORE averaging. Require upstream effect above rotated control, both directions and endings, paired 95% lower >0 with 10000 panel-stratified draws and positive means in both panels. Also report strict switches and residual effect. No exclusivity or storage claim.",
}


def rows():
    data = previous.rows(SEED)
    for r in data:
        r["id"] = r["id"].replace("partition-", "depend-")
    return data


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest([data, [project.fit.factor.render(r) for r in data]])
    }
