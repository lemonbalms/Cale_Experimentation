"""Learn a language-specific mean direction and nested bases on independent lists."""

import numpy as np

from experiments.cale import causal_length as length
from experiments.cale import causal_update as update
from experiments.cale import causal_weight as weight
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "axis-21"
FIT = 280060
TEST = 280061
FORMS = length.FORMS
RANKS = (1, 4, 16)
ARMS = (
    "base",
    "local",
    "own",
    "foreign",
    "rotate",
    *(f"{kind}{rank}" for rank in RANKS for kind in ("project", "rest")),
    "noop",
)
RULES = {
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "arms": list(ARMS),
    "fit": FIT,
    "test": TEST,
    "design": "Independent groups of 48 list pairs, each with lengths 4/5, left/right and two end ranks. Form subspaces from right-counting inputs only, separately for Korean and English. Test both languages and both sides with locked directions. No labels or test activations used during fitting.",
    "fit_signal": "Capture the difference in unit key 15 at first option digit caused by the space token of the other end rank, with positive orientation first from end to second. First axis is mean direction. Subsequent 15 come from the uncentered SVD of residuals orthogonal to the mean. Keep raw mean scale and store fit inputs as float32.",
    "tests": "Manipulate only key 15 at first option digit. Local is live opposite space transfer. Own and foreign signed means use no donor for the current list; rotate is a matched tangent rotation of foreign, with normalized step length error under 5%. Project and rest split local unit-key delta into a projection onto the other language basis and the residual. The model renormalizes each edited key. Only heads 30 and 31 are emitted. Self/noop checks remain exact.",
    "fixed": "Primary generalization: both languages, original >25% and positive preference per form; local, foreign and foreign minus absolute rotation each require pooled lower 95% bound >0 and positive means per length, template and end rank. Judge right and left separately. Report own mean and negative results too.",
    "compact": "Starting at rank 16 and proceeding to 4 then 1 only while passing, test both languages per side. Local and projected transfer and local minus residual require positive means per template, length and rank plus pooled paired lower 95% bounds >0. In addition projected and local minus residual must each attain half the local mean per length. Report descriptive results for all ranks. 10000 paired list bootstrap draws stratified by template. Projection uses the live donor; it is not standalone synthesis.",
}


def fit_rows():
    return length.inputs(FIT, length.SEED, update.SEED)


def rows():
    return length.inputs(TEST, length.SEED, update.SEED, FIT)


def contract():
    return RULES | {
        phase: lab_plan.digest([data, [lab_plan.text(r) for r in data]])
        for phase, data in (("fit_input", fit_rows()), ("test_input", rows()))
    }


def learn(vectors):
    check(
        vectors.shape == (192, 128) and np.isfinite(vectors).all(), "wrong training set"
    )
    x = vectors.astype(np.float64)
    mean = x.mean(axis=0)
    check(np.linalg.norm(mean) > 1e-6, "zero axis")
    axis = mean / np.linalg.norm(mean)
    residual = x - np.outer(x @ axis, axis)
    _, values, v = np.linalg.svd(residual, full_matrices=False)
    check(values[14] > 1.0e-8, "insufficient rank")
    basis = np.vstack([axis, v[:15]])
    check(np.allclose(basis @ basis.T, np.eye(16), atol=1.0e-7), "not orthonormal")
    return mean.astype(np.float32), basis.astype(np.float32)
