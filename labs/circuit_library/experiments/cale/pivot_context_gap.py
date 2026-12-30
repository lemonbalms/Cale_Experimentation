"""Separate exploratory 408 from the blind check on the pending 409 factorial."""

import json

from experiments.cale import lab_plan
from experiments.cale import pivot_deposit as p

PLAN = {
    "discovery": 408,
    "held_out": 409,
    "timing": "After descriptive 408 core and gate means but before inspecting any 409 outcomes. This is a separate auxiliary analysis. Do not merge into the two original testing families.",
    "question": "Can the ordered gap in two recipient contexts be written as a context-only baseline plus one common possibly nonlinear function of head 5? Context can include the whole prefix and all other heads. A null result would not establish this form.",
    "contrast": "For a stem let native x=norm(A,a), y=norm(B,b), mixed z=norm(B,a) and w=norm(A,b). For the first recipient take its ordered endpoint margin loss under full exchange minus losses under the isolated core and gate moves. For the other recipient use its own oppositely oriented margin. The paired half sum is [F1(z)+F1(w)-F1(x)-F1(y)-F2(z)-F2(w)+F2(x)+F2(y)]/2 with both F measured left minus right. It is exactly zero for F_i(h)=a_i+f(h). The output of the gated norm can have any interaction internally under this null. Test the measured logits, not an idealized exact-arithmetic model.",
    "identification": "408 live norm switches two separate inputs. 409 bit mask 7 must reproduce peer core exactly with original gate, and gate-only uses the peer gate. Require containment and restoration checks of the originating runs, and verify closure of the projected full minus the two projected single changes across paired endpoints within 1e-6 for every row. The archives expose scalar projections, not the whole head vectors. No claim about which downstream path, physical head features or mechanism produces any residual.",
    "evaluation": "Per experiment, panel, verb and wording reconstruct all 96 paired residuals directly from the letters. Test last and last minus first in both signs on the same two endpoint labels. Require positive direction for both metrics on all four wordings and valid original baseline for a panel-wide result. Report JE and AC independently. Keep failures. Use all four 24-stem means and both fixed 1.2M bootstrap runs, one-sided .025/256, 96 tests for the two datasets combined. Only 409 is a held-out test. No testing on top-1.",
}


def spec():
    return {"plan": lab_plan.digest(PLAN), "inputs": p.spec()}


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
