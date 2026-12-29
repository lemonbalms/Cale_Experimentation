"""Control for mixing unequal head blocks in a multi-head perturbation."""

from experiments.cale import causal_bundle as prior
from experiments.cale import causal_conduit as design
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "within-62"
SEED = 280105
weight = design.weight
project = design.project
LOCK = "ea6156b4c858394cfbb2aa6874bb9c2e4f351370b0bdfc1a9752beb10662cbf0"
SETS = ("lead", "rest", "four")
SHIFTS = (37, 71)
DIRECT = tuple(f"{k}_{n}" for k in SETS for n in SHIFTS)
EXTRA = tuple("given_" + k for k in DIRECT if not k.startswith("four"))
CONTROLS = (*DIRECT, *EXTRA, "cross")
ARMS = (
    *design.REFERENCE,
    *(op + "_" + k for k in SETS for op in ("put", "hold")),
    *(op + "_" + k for k in CONTROLS for op in ("noise", "sham")),
    "replay_put",
    "replay_hold",
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "ranking": LOCK,
    "arms": list(ARMS),
    "design": "Fresh 48 paired lists, same L19 to L23 relay. L21 lead H31, rest H29/25/30, four together on all option tokens. Replay both four interventions from disjoint pieces and require exact scores. Cross replicate bundle-60 four-head rotation of 37 on concatenated coordinates. Separately rotate by 37 and 71 WITHIN every selected 128-dim head. Match BF16 perturbation norm within 3% per head and prompt on each background. No mixing between heads for within tests.",
    "tests": "Require junction-58 references and both positive transplant and positive relay minus hold in each ending and direction, and both effects above absolute matched perturbations separately for both within rotations. Two-sided Bonferroni 98.3333% intervals (0.05/3), both panel means positive, 10000 paired stratified list redraws. Separately report four cross replication at 95%, no substitution for within criteria.",
    "conditional": "With the complementary subset already forced to donor, compare additionally transferring the candidate to keeping it intact or rotating it (same two controls). For hold, use change toward loss. Both raw increments and matched net increments must be positive using Bonferroni 97.5% over lead and rest. Require whole within test before claiming incremental evidence. No attribution of individual necessity from group effects.",
}


def subsets(root):
    r = preflight.read(root / prior.NAME / "report.json")
    check(lab_plan.digest(r) == LOCK and "h4" in r["passed"], "incorrect prior")
    four = r["subsets"]["h4"]
    check(four == [31, 29, 25, 30], "wrong subset")
    return {"lead": four[:1], "rest": four[1:], "four": four}


def rows():
    return design.fresh(SEED, "within")


def contract():
    return design.seal(rows(), RULES)
