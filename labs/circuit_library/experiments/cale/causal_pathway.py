"""Replicate the downstream candidates and intervene on one signal from layer 21."""

from experiments.cale import causal_address as previous
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "pathway-42"
SEED = 280083
weight = previous.weight
project = previous.project
explore = previous.previous.earlier
FORMS = previous.FORMS
DISCOVERY = "e2b4621da40e2707dd164c268e24284c4656c9514945cafa5b8cd7b4602615c6"
DIRECT = {28: "slot", 38: "letter"}
PATHS = {"38": (38,), "31": (31,), "joint": (31, 38)}
ARMS = (
    "base",
    "noop",
    "transfer",
    "stop",
    "restore",
    *(k + str(i) for i in DIRECT for k in ("letter", "slot", "scaled")),
    *(k + t for k in ("only", "except") for t in PATHS),
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "basis": project.LOCK,
    "discovery": DISCOVERY,
    "arms": list(ARMS),
    "design": "48 disjoint lists, printed-letter and physical-slot changes. Direct replication of the nominated 38 letter and 28 slot tests. At the final real token, exchange the tested attention output only. Compare to the rival in raw and matched-norm versions, <3% relative error. Require nominated change positive and above absolute rival for both contrasts. Report 28 even if weak at discovery.",
    "path": "At layer 21 transfer just the opposite-rank projection onto the one opposite-language training axis, only both candidate final digits. At final real token clamp attention outputs in 22..39 to clean except at 38, or changed except at 38. Also test 31 (alternative with large English discovery effect) and both together. Stop all and restore all exactly. Other positions unchanged by downstream clamps. Require total positive, only minus base and transfer minus except positive. Require both contrasts above half full for majority.",
    "criteria": "Native gate as project-37. For each endpoint use paired-list 95% lower above zero, positive layout, template and rank means, both languages. Primary joint finding requires direct letter replication and path at 38 separately. No claim of a direct synapse or unique route. 31 and joint analyses secondary.",
}


def rows():
    return explore.fresh(SEED, explore.SEED, previous.previous.SEED, previous.SEED)


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest([data, [project.fit.factor.render(r) for r in data]])
    }


def validate(root):
    trained = project.locked(root)
    d = preflight.read(root / explore.NAME / "report.json")
    check(
        lab_plan.digest(d) == DISCOVERY
        and all(d["selection"][k]["layer"] == i for i, k in DIRECT.items()),
        "changed candidates",
    )
    return trained
