"""Cross-language held-out test of the rank of a choice-signal subspace."""

from experiments.cale import causal_basis as fit
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "project-37"
SEED = 280078
LOCK = "c69940f05b805083a6cb9756356bbe1becd2627842e5fa3fc05bc7acc426256c"
weight = fit.weight
FORMS = fit.FORMS
WIDTHS = fit.WIDTHS
ARMS = (
    "base",
    "noop",
    "transfer",
    "restore",
    "other",
    *(f"{k}{d}" for d in WIDTHS for k in ("send", "rest", "plus", "minus")),
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "basis": LOCK,
    "arms": list(ARMS),
    "design": "48 disjoint lists with slots and printed letters permuted as roles-35. Use the opposite language basis from basis-36 only. Transfer opposite rank minus current rank on the final digits of the two candidate options, heads 30/31, layer 21. Choose neither candidate by its answer. For each d send the d-dimensional projection, or its complement only. Reconstruct original donor with both.",
    "controls": "Apply the same norm at the same two slots in a fixed Gaussian direction per physical site, orthogonal to the 16-axis span, both signs. Also apply the 1-D projection at two noncandidate final digits. Match joint realized norm after cast to within 3%. Record zero edits. Random generator seed 280078. Do not retune on accuracy.",
    "criteria": "Each layout needs >24/96 original and positive preference in both languages. Positive full transfer, send, full minus complement, send minus per-item maximum absolute random movement, and for d=1 also send minus absolute other-location movement. Test dominance separately by send and full-minus-complement each exceeding half full. Require paired-list lower 95% above zero with positive template, rank, layout means in both languages as factor-31. d=1 primary, 4,16 secondary, report all. Report projection alignment with selected slot separately after inference.",
}


def rows():
    return fit.fresh(SEED, fit.SEED)


def contract():
    batch = rows()
    return RULES | {
        "rows": lab_plan.digest([batch, [fit.factor.render(r) for r in batch]])
    }


def locked(root):
    report = preflight.read(root / fit.NAME / "report.json")
    check(lab_plan.digest(report) == LOCK, "unverified training basis")
    return report
