"""Exhaust the combinations of five disjoint post-layer-19 regions."""

from experiments.cale import causal_phrase as phrase
from experiments.cale import lab_plan, preflight

NAME = "partition-53"
SEED = 280095
weight = phrase.weight
project = phrase.project
REGIONS = ("cue", "question", "list", "choices", "readout")
ARMS = (
    "base",
    "noop",
    *(f"mix_{j}" for j in range(1, 16)),
    "whole",
    "last",
    "restore",
    *("control_" + s for s in REGIONS),
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "arms": list(ARMS),
    "design": "Fresh 48 lists. Natural right first item. B vs remove noun prefix, crossed with both endings from wordparts-48. Same numbers, choice order, length and positions within pair. After L19 only the three tokens 23:26 differ in input IDs. Swap residuals in five disjoint regions: changed tokens, rest of request, source list line, printed options line, answer instruction through last input.",
    "grid": "All 32 subsets. For masks 0..15 on original, use omission state for the selected regions. For masks 16..31 use complementary swaps with omitted-prefix receiver. Require unchanged prior prefix, full swap to equal paired scores, explicit last region alone equal mask 15 with opposite receiver, and undo whole to recover base. At each single region compare a cyclically rotated perturbation (257 coordinates, joint norm within 3%).",
    "primary": "Natural right first. Require baseline strict omission gain and target-minus-opposite logit gain in both endings. For each region estimate Shapley contribution to that logit gap by averaging marginal changes over all 120 region orders. Check additivity per list. Require positive contribution, single region effect and single minus absolute rotated effect in BOTH directions and endings. For these tests use two-sided Bonferroni intervals over five regions (99% each), 10000 paired-list draws as recenter-45 and positive means in both panels. Claim majority only if contribution exceeds half total with same rule.",
    "switch": "Report strict simultaneous leftmost-to-rightmost and rightmost-to-leftmost single-site switches on same list vs matched control. Require positive pairwise excess over control in both endings for replication. Report common list intersections. Show exact two-region interaction at empty background for exploration. No storage or exclusivity inference.",
}


def rows(seed=SEED):
    result = []
    for r in phrase.previous.rows(seed):
        if r["left"] or r["k"] != 1:
            continue
        i = len(result)
        q = r["question"].splitlines()
        q[1] = phrase.previous.prior.phrase((7, 6, 3, 2)[i % 4], False, 1)
        del r["pieces"]
        r.update(id=f"partition-{i}", style=i % 4, question="\n".join(q))
        result.append(r)
    return result


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest([data, [project.fit.factor.render(r) for r in data]])
    }
