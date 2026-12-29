"""Validate a frozen order contrast in independent lists; no fit on answers."""

from experiments.cale import causal_offset as fit
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "recenter-45"
SEED = 280086
LOCK = "0682e41e64b6e451043fa84f9cf3e24b5731f4472feac0701c2c52c124a1214b"
weight = fit.weight
project = fit.project
ARMS = (
    "base",
    "noop",
    "adjust",
    "opposite",
    "restore",
    "plus0",
    "minus0",
    "plus1",
    "minus1",
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "basis": project.LOCK,
    "offset": LOCK,
    "arms": list(ARMS),
    "design": fit.RULES["design"].split(" Record")[0]
    + " Independent lists. Use offset-44 means unchanged even when sign changes. Known source roles are required, question rank and answer are not used by the edit. Score A-D only.",
    "operation": fit.RULES["fit"]
    + " Also apply its negative, remove the realized BF16 change for exact replay, test two fixed unit Gaussian directions orthogonal to the 16-dimensional training span in both signs, matched joint norm after BF16 within 3% per item. Require original >25% and positive mean correct-over-rival score per source order and template for performance claims.",
    "representation": "d is last minus penultimate even for rank 2. Average over both rank queries and both source orders within each list. This estimates a source-role offset; half-difference across orders estimates preference for a fixed number/option. Primary original_right Korean. Require penultimate role preference above absolute fixed preference and stronger than English, positive rank response, both templates. Test phrase change separately via original_right to new_right (pooled change toward last and both panels positive). Test sign transfer in all cells as exploratory.",
    "behavior": "For each style test absolute role offset reduction, gain in strict two-candidate readout and change in final letter gap along sign of correction above largest absolute control, plus reverse shift under opposite edit. Test last gain and penultimate loss separately. Improvement requires native gate, positive paired change of four-way accuracy, neither rank harmed in either panel or order. Positive claims require stratified 10000 list-paired 95% lower >0 plus both panel means positive; directional movement also both rank and order means positive. Additional styles and languages are secondary, no aggregate claim from a subset.",
}


def rows():
    return fit.fresh(SEED, fit.SEED)


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest([data, [fit.factor.render(r) for r in data]])
    }


def locked(root):
    a = preflight.read(root / fit.NAME / "report.json")
    check(lab_plan.digest(a) == LOCK, "changed offset calibration")
    return a


def dose(r, calibration):
    c = calibration[r["lang"]][r["style"]]["role"][r["panel"]]
    last, previous = r["list"][-1], r["list"][-2]
    return [
        -c / 2 if x == last else c / 2 if x == previous else 0.0 for x in r["options"]
    ]
