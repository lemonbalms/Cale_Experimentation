"""Does the third list item compete with the fourth-rank answer regardless of value?"""

from experiments.cale import causal_flow as prior
from experiments.cale.causal_stats import check

NAME = "rivals-86"
SEED = 280135
weight = prior.weight
project = prior.project
BATCH = 8
ARMS = prior.ARMS
RULES = {
    "seed": SEED,
    "model": prior.RULES["model"],
    "heads": weight.LOCK,
    "arms": list(ARMS),
    "design": "부터 without 끝. Swap only items at list positions two and three, keeping options, endpoints and true answer identical. 48 lists, two balanced panels, both sides, rank one vs four, two endings, two orders per list. In each case score the displayed letter corresponding to the third minus the second item in the receiver's own list. No endpoint filtering or outcome-oriented signs.",
    "baseline": "For each side and ending average both counterbalanced orders within each list. At rank four require positive third-minus-second margin and strict A-D win-rate difference. Also require larger margin and win-rate differences than at rank one. Report each order, interior reversals with fixed displayed numbers, ties and truth separately. Test right and left independently requiring both endings. Same two-panel, 10000 draw 97.5% paired list bootstrap lower bounds over two sides throughout.",
    "intervention": "L19 transfer only the four digit positions belonging to items two and three. L23 transfer only the two complete 6-token option blocks corresponding to those middle items, from the modified run onto the untouched run. Also cut, recover, and directly transfer these blocks between the two natural runs. At both layers require exact sites and fixed A-D layout. Compare two matched rotations, 257 and 911 (relative norm error below 3 percent), for each edit including cut on modified background. Require exact recovery of send.",
    "path": "For each side at rank four require reduction in third-minus-second margin on source, relay, send minus cut and direct L23 transplant. Each order and ending must exceed both absolute controls. Separately require larger reductions than at matched rank one for ordinal selectivity. Require both studies independently. Report rank one effects even when larger. A positive route without behavior does not establish the ranking error.",
    "individual": "Require third as strict winner under both natural orders, then second after source, induced relay, direct transfer and recovery, back to third after cut, each rotation holding its background answer. Count cumulative per-side per-ending per-rank cases out of all 48, 1-based intersections across endings. Require shared cases in both panels per side and rank in both experiments for reproducible item-level evidence.",
    "replication": "Freeze rivals-86 and rivalcheck-87 before reading scores. Next seed 280134 was excluded before inference by the existing earlier-state list overlap test. No pooling trials.",
}


def permute(r, j):
    original = r["list"]
    values = [original[i] for i in ((0, 2, 1, 3) if j else range(4))]
    text = r["question"]
    a, b = (", ".join(x) for x in (original, values))
    check(text.count(a) == 1, "missing list")
    return r | {
        "id": r["id"] + f"-o{j}",
        "swap": j,
        "list": values,
        "question": text.replace(a, b),
        "second": r["options"].index(values[1]),
        "third": r["options"].index(values[2]),
    }


def fresh(seed, name):
    rows = [r for r in prior.fresh(seed, name) if r["suffix"] == 1]
    return [
        permute(r, j)
        for i in range(0, len(rows), 4)
        for j in (0, 1)
        for r in rows[i : i + 4]
    ]


def rows():
    return fresh(SEED, "rivals")


def contract():
    return prior.screen.design.seal(rows(), RULES)
