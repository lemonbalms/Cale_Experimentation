"""Matched filter perturbations and their effects on the choice direction."""

from experiments.cale import causal_kernel as kernel
from experiments.cale import causal_pathway as prior
from experiments.cale import lab_plan, preflight

NAME = "lag-43"
SEED = 280084
weight = prior.weight
project = prior.project
FORMS = prior.FORMS
ARMS = (
    "base",
    "noop",
    "lag",
    "other",
    "scaled",
    "permute",
    "first",
    "except_first",
    "restore",
    "digits",
    "elsewhere",
    "axis",
    "residual",
    "rebuild",
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "basis": project.LOCK,
    "parameter": kernel.KEY,
    "calibration": kernel.center.CENTER,
    "arms": list(ARMS),
    "design": "48 new lists with letter and option permutations. Repeat K15 lag-1 deletion on the full sequence at layer 21. Repeat nearest lag deletion and scaled K12. Match norm of the lag perturbation toward a one-coordinate cyclic shift to the deletion (<1% after BF16). The latter is interpolation toward a permutation. Reload 128 BF16 coefficients from disk and require exact original tensor and score recovery.",
    "split": "Allow the filtered change at the first option digit only or everywhere except there. Measure interaction. At preprojection transmit lag change at four final digits only versus elsewhere, project just these digit changes onto the single opposite-language axis from basis-36, or remove only that projection from full lag. Require full change after reassembly. Verify unaffected heads on these forward passes.",
    "tests": "Original criteria as project-37. Repeat first-digit angle gap collapse (rank 2 minus rank 1) and measure loss of correct minus opposite choice projection on final digits. Require positive baseline and positive reduction for each. For angle use list bootstrap over paired differences with both templates and layouts positive. For behavioral dependence require positive lag, lag above each signed weight control and fewer correct using paired evidence. Report whether matched shift causes greater damage than deletion. For mediation require dependence, positive axis alone and lag minus residual. Report interaction separately. Each signed test requires 95% paired lower, both template, layout and rank means positive, across languages, 10000 draws as factor-31. No claim that an effect is exclusive.",
}


def rows():
    return prior.explore.fresh(
        SEED,
        prior.explore.SEED,
        prior.previous.previous.SEED,
        prior.previous.SEED,
        prior.SEED,
    )


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest([data, [project.fit.factor.render(r) for r in data]])
    }
