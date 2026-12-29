"""Conditional decomposition of the layer-24 two-site retention effect."""

import json

from experiments.cale import lab_plan
from experiments.cale import match_plan as parent
from experiments.cale.causal_stats import check

MODE = "letter-tag"
PARTS = ("residual", "attention", "experts")
PASS_CONTROLS = ("m0", "m2", "m4", "m6", "pass.n0", "pass.n1", "other")
CUT_CONTROLS = ("m7", "m5", "m3", "cut.n0", "cut.n1")
BRANCHES = (
    *(f"m{v}" for v in range(8)),
    "pass.n0",
    "pass.n1",
    "cut.n0",
    "cut.n1",
    "other",
)
ARMS = tuple(f"{bg}.{arm}" for bg in ("live", "lock") for arm in BRANCHES)
KEYS = ["base"] + [arm + suffix for arm in ARMS for suffix in ("", ".fixed")]
PLAN = {
    "parent": lab_plan.digest(parent.RULES),
    "signed": {str(k): v for k, v in parent.SIGNED.items()},
    "timing": "Secondary mechanism analysis designed after inspecting 206, during 207. Reuses the exact 206 and 207 inputs, not a new independent task. The complete 207 tests and these decompositions have not been opened at design time.",
    "gate": "Only if the original letter-tag transfer AND path tests pass jointly under ordinary and fixed final expert execution at both placements in both cohorts. No requirement that the transfer be donor-selective. Interpret at most as a mechanism of this induced effect.",
    "scope": "For XOR1 label-only donors change both candidate label states at layer index 23. Record original and edited realized operands of layer 24. At the two labels independently of all remaining positions, write (R+A)+E in the actual dtype. R is input to 24. A and E include the attention and combined MoE injection weights respectively. No recomputation of E for mixed states. Every remaining position at the output of 24 is native.",
    "parts": list(PARTS),
    "branches": list(BRANCHES),
    "masks": "Edited operands have bits R=1 A=2 E=4. Score all eight. Mask zero must replay the native state. Mask seven must replay the two-site keep state from the earlier experiment. Require independent exact four-score replays for both in all four layouts. Reinsert R into 6 and restore R in 1 by direct operand assignment. Never subtract rounded tensors to recover an operand.",
    "prediction": "R alone (1) should reproduce mask 7 better than A, E or A+E. Removing R (6) should restore the original better than removing A or E. Direct writes need not be small or independent. No post hoc conversion of a failed comparison to an alternative component claim.",
    "pass": list(PASS_CONTROLS),
    "cut": list(CUT_CONTROLS),
    "controls": "Each direction control permutes the actual final two-site displacement (0 to 1 for pass and 7 to 6 for cut), relative error <=1e-9 per token. Other copies the corresponding R-only change at the two distractor labels from the same donor, using native A and E at those positions. It need not have the same length. Lock suppresses numerical changes before the actual physical pair after each subsequent layer.",
    "decision": "For pass require positive preference for swapped and greater preference than each pass control. For cut require positive original preference and greater preference than each cut control. For both require smaller distance to the intended endpoint (m7 or m0) than every corresponding control. Preference uses target logit minus strongest rival, and +1 for unique target win else -1. Distance uses absolute difference of swapped-vs-strongest margin in both directions, and inequality of winners including a fifth tie code. Report each arm and all eight raw combinations, descriptive factorial effects and individual switches. Report similarity to the intact donor separately.",
    "units": "All 96 lists per cohort with 32 cells, no correctness filtering. As in match_report, four positive 24-list panels AND positive lower one-sided 0.025/1024 limit from 100000 stratified PCG64(291953) paired draws, for each term, pooled and each placement, live and fixed, both cohorts. Lock tests are separate. Ties and third choices cannot support a positive preference.",
    "limits": "This isolates already realized additions conditional on an established perturbation. It does not identify an unmodified model's unique computation, independently learned weight functions, or storage. A separate confirmation on new lists is needed.",
}


def parent_gate(audit):
    check(
        audit["rules"] == PLAN["parent"]
        and set(audit["groups"]) == set(parent.COHORTS),
        "parent contract",
    )
    for g in parent.COHORTS:
        for layout in ("live", "fixed"):
            row = audit["groups"][g]["layouts"][layout]["placements"][MODE]
            check(
                all(row[key] is True for key in ("primary", "path", "route")),
                "unconfirmed route",
            )
    check(
        audit["joint"]["placements"]["live_fixed"][MODE]["route"] is True,
        "joint rejection",
    )


if __name__ == "__main__":
    print(json.dumps(PLAN, indent=2, allow_nan=False))
