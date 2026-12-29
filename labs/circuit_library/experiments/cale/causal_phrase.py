"""Cross two single edits of the same natural Korean question."""

from experiments.cale import causal_segment as previous
from experiments.cale import lab_plan, preflight

NAME = "phrase-50"
SEED = 280092
weight = previous.weight
project = previous.project
ARMS = previous.ARMS
CELLS = ("original_p", "omit", "original_c", "count")
CODES = (7, 6, 7, 5)
RULES = {
    "model": preflight.REVISION,
    "seed": SEED,
    "selection": weight.LOCK,
    "basis": project.LOCK,
    "arms": list(ARMS),
    "design": "48 new Korean lists, balanced 24 permutations per half, both sides, ranks 1 and 2. Two pairs: B vs remove only the noun prefix, B vs change only the counting phrase. Same request ending. Duplicate B within batch, require identical scores and projections, never treat as independent. Natural tokenization, align all options by role not absolute length.",
    "primary": "Rank 1. For each contrast require positive right strict accuracy gain, strict joint accuracy gain (both sides of each list), right and across-side mean target-minus-mirror logit gains. Require paired 95% lower >0 and positive means in both panels of 24 (10000 draws, recenter-45) in every required test. Joint claims require BOTH contrasts. Report rank 2 separately.",
    "path": "Swap each pair (batch index xor 2), L21 H30/31 preprojection at four final digits. Same axis, matched orthogonal control, remainder and exact reconstruction as segment-49. On right require positive effects of full, axis, full minus remainder, and axis minus absolute random on target-minus-mirror (reverse sign for B sent to stronger question), both directions. Separate test for directional sensitivity averaging signed effects across left and right.",
    "switch": "Count only simultaneous strict mirror-to-gold on B AND strict gold-to-mirror on paired variant for same list and rank on right. To claim reproducible two-way flips require positive rate and positive rate minus random with same tests above. No exclusion of baseline failures, ties or non-end winners from denominator. Report counts and identities, and full and remainder controls too.",
}


def rows():
    data = previous.rows(SEED)
    for i, r in enumerate(data):
        j = (i % 8) // 2
        q = r["question"].splitlines()
        q[1] = previous.prior.phrase(CODES[j], r["left"], r["k"])
        del r["pieces"]
        r.update(id=f"phrase-{i}", style=CELLS[j], question="\n".join(q))
    return data


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest([data, [project.fit.factor.render(r) for r in data]])
    }
