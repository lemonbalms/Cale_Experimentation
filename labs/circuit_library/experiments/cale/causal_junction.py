"""Validate the discovery ranking and joint interventions on unseen lists."""

from experiments.cale import causal_conduit as prior
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "junction-58"
SEED = 280100
weight = prior.weight
project = prior.project
LOCK = "b420419e4e5f137725ea4f55234e0c354c3d436a1441ac748c3be1ec15860cab"
SINGLES = ("a", "b", "m", "n")
GROUPS = {"ab": "ab", "mn": "mn", "am": "am", "all": "abmn"}
ARMS = (
    *prior.REFERENCE,
    *(op + "_" + s for s in SINGLES for op in ("put", "hold", "noise", "sham")),
    *(op + "_" + s for s in GROUPS for op in ("put", "hold")),
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "ranking": LOCK,
    "arms": list(ARMS),
    "design": "48 new right-first lists, both natural endings, all option permutations. Same L19 stimulus, post-L23 display-only relay and rotated references as conduit-57. Take two highest-ranked attention (a,b) and combined MoE (m,n) modules frozen from discovery. Independently force only output of that module at the 24 displayed choice tokens into clean or clamp to clean in swap. Same-site cyclic rotation of delta by 257 channels at both backgrounds (<3% norm error).",
    "joint": "Force both attention, both MoE, leading attention with leading MoE, and all four together. Also clamp the same sets. Each output from the unaltered clean or source-swapped trajectory, never a fresh prompt donor. Report remaining relay, gain in loss above each singleton and contribution of leading MoE given leading attention. Secondary joint contrasts not used to upgrade singles.",
    "tests": "For each component require positive put and relay minus hold and each above absolute matched same-site perturbation on its own background. Bonferroni intervals for four candidates, two-sided 98.75%, 10000 paired list resamples stratified by panel, both panel means positive. Both directions and endings. Source and relay must pass linepath-56 reference tests (95%) separately for joint support. Report behavior and conditional results even on failure.",
}


def selected(root):
    report = preflight.read(root / prior.NAME / "report.json")
    check(lab_plan.digest(report) == LOCK, "discovery ranking changed")
    d = report["order"]
    return dict(zip(SINGLES, d["attn"][:2] + d["moe"][:2], strict=True))


def rows():
    return prior.fresh(SEED, "junction")


def contract():
    return prior.seal(rows(), RULES)
