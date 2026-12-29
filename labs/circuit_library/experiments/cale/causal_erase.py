"""Single-example neutralization of option contrasts without an answer key."""

from experiments.cale import causal_project as project
from experiments.cale import lab_plan, preflight

NAME = "erase-38"
SEED = 280079
weight = project.weight
FORMS = project.FORMS
MODES = {"erase": -1, "flip": -2, "boost": 1}
ARMS = (
    "base",
    "noop",
    "restore",
    *(k + suffix for k in MODES for suffix in ("", "_plus", "_minus")),
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "basis": project.LOCK,
    "arms": list(ARMS),
    "design": "48 new lists, four layouts as roles-35. Use the opposite language 1-D direction without reading any other example at inference. Treat all four displayed positions symmetrically. Subtract the per-example mean from the four projections on the frozen axis. Apply -1, -2 or +1 times these centered projections back along the axis at the four final digits to erase, reverse or double the contrast. Recover input by restoring the erased component. Activation intervention has no answer, candidate subset, donor or rank input.",
    "controls": "Apply the same per-slot coefficients along an orthogonal Gaussian unit direction and its negative, with post-cast joint norm matched to within 3%. Evaluate unique top projection among four as a descriptive diagnostic, ties not counted.",
    "criteria": "Native criteria as project-37. Require both erase and flip to move the margin toward opposite rank, each above per-item max absolute matched random changes. Separately test flip minus erase and boost toward correct, also versus max absolute random effect. For accuracy report raw, signed loss for erase and flip or gain for boost with paired 95% and transitions. All positive contrasts need paired 95% lower and two rank, two template and four layout means positive, in both languages. The margin and accuracy criteria are separate. Same stratified 10000 list draws.",
}


def rows():
    return project.fit.fresh(SEED, project.fit.SEED, project.SEED)


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest([data, [project.fit.factor.render(r) for r in data]])
    }
