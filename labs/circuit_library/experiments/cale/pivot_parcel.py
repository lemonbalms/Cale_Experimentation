"""Independent replication of the four-position window selected in 410."""

import json

from experiments.cale import lab_plan
from experiments.cale import pivot_weave as shared

ROOT, PRIOR, AXES = shared.ROOT, shared.PRIOR, shared.AXES
PANELS, FRAMES, pairs = shared.PANELS, shared.FRAMES, shared.pairs
FAMILY = 6144
GROUPS = {"pair": (61, 63), "tail": (60, 61, 62, 63)}
CONTROLS = ("all", "pair", "tail", "gate", "axis", "back")
ARMS = (
    "native.clean",
    "native.swap",
    "gate",
    "core",
    "all",
    "tail.only",
    "tail.omit",
    "pair.only",
    "pair.omit",
    "combined",
    "other",
    *(
        tag + "." + s
        for tag in ("all", "pair", "tail", "gate", "tail_given_gate", "gate_given_tail")
        for s in ("plus", "minus")
    ),
    "axis",
    "rest",
    "plus",
    "minus",
    "back_plus",
    "back_minus",
)
PLAN = {
    "version": 413,
    "family": FAMILY,
    "arms": ARMS,
    "groups": GROUPS,
    "timing": "After 410 and before inspecting 411 outcomes, on the as yet unevaluated lists of 412. Independent of 410 and 411. Shares inputs, trunk, weights and the native, gate, core and whole head checks with 412. Do not count 412 as an independent replication of 413.",
    "question": "Can the last four filtered values alone transfer the value effect, and together with the norm gate transfer the head effect? Evaluate the complement and isolate the B-D component after recomputation. Test pair and tail versus all as in 410. No tuning by panel.",
    "interventions": "In layer 38 head 5 swap filtered V at 61 and 63 or at 60..63, or all other V. Keep final Q and K/decay/beta. Combine swapped tail V with peer gate. Use reciprocal crossed core and native gate to switch just the complement (all non-tail values and addressing with native tail and gate). Verify double reversal, 38 and 39 restoration and four scores identical with 412. Control V and gate at native and under the other change by both rotations. After their joint change, pass the scalar from 403 or the remainder alone, with both rotations in each direction.",
    "terms": "Test all V positive and above turns, for each subset seven site tests as 410, tail over pair and omit pair over omit tail. Gate alone positive and above turns. For combined vs full head test both positive, full minus other positive, combined >.8 full, |other|<.2 full, +/- .05 equivalence for combined vs full and other vs zero. Each conditional increase must be positive and exceed both matching conditional controls. Also test both signs of interaction and all 17 scalar split contrasts as 407 using combined as whole. Do not infer equivalence, additivity, or accuracy from relative retention.",
    "gates": "410 original and pooled dose checks. Both last and last minus first, four blocks and both 1.2M stratified lower bounds. Eight cells required per panel. Exact paired strict wins on both cues both directions all edited arms. 3+14+2+3+10+6+2+17=57 per metric. 24*(114+112)=5424 tests. Use .025/6144. Full vocabulary and strongest rival lead collected. 412 adjudicated independently.",
}


def spec():
    parent = shared.spec()
    return {
        "plan": lab_plan.digest(PLAN),
        "index": parent["index"],
        "prior": parent,
        "pairs": parent["pairs"],
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
