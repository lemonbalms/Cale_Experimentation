"""Precommit a numerical counterfactual before observing any patched answer scores."""

from experiments.cale import companions_plan as parent
from experiments.cale import lab_plan
from experiments.cale.causal_stats import check

MODES = ("native", "zero", "undo", "later", "all", "back", "alone")
TARGETS = ("0", "3")
SIDES = ("a", "b")
STAGES = ("gate", "up", "silu", "product", "down", "weighted", "out")
RULES = {
    "revision": parent.RULES["revision"],
    "parent": lab_plan.digest(parent.RULES),
    "scope": "Diagnostic on the existing 214 and 215 BD lists. The first list of 214a was inspected for arithmetic only before this plan. No new independent evidence from reusing these lists. Do not select errors, non-ties or switches for primary tests.",
    "task": "Keep each 95-token BD row at index 0. Gold D, second number, target standard 0 or double fused 3. Compare the same seven peers with masks a=0 and b=3 in both directions. Fixed bf16 grouped Qwen4, original eight-row live context in every run. Use all 16 lists per shard.",
    "modes": list(MODES),
    "native": "Unedited original. Require exact replay of all four target scores and all seven peer scores on both sides.",
    "zero": "Replace just the target routed expert output at layer 0 by its counterpart, both directions. Verify the entire target layer output equals donor and other seven layer outputs equal own. Later layers run normally with the actual seven peers.",
    "undo": "Apply zero, then restore just that routed output from a saved independent native call. Full forward, not cached scores. Require exact own target and peer scores.",
    "later": "Leave layer 0 unchanged, then use only the opposite native peer count histogram for layers 1-39. Compare against all to estimate the conditional role of layer 0 in each fixed later schedule.",
    "all": "Replace only the arithmetic context of the target's routed experts at each layer with the opposite peer counts. Fill all synthetic peer vectors and weights with zeros and order their routes by ID. Do not export peer activations or copy target hidden states. Run live target routing; record target equality after each layer and four-score replay of opposite.",
    "back": "At each layer apply all, then replace the alternate target calculation by the live target calculation using the original peer histogram with zeros. Require return to original target.",
    "alone": "Use the current target's 95 tokens only for expert computation in all 40 layers, keeping full batches for attention, routing, residuals and shared experts. Require equality between contexts throughout. Compare with previously measured true solo logits separately.",
    "arithmetic": "At layer 0 require exact target order, input and route weights. For all lists compare grouped gate/up, SiLU, product, down, weighted product and sum, zeroing peer vectors, target-first packing, individual single-row linear calls, and reciprocal product clamps. Also test disabling BF16 reduced-precision reductions only inside these layer 0 projections. No claim about undocumented kernel internals.",
    "criteria": "Report each cohort and target separately. Exact claims require all examples. First-stage localization requires gate or up changes, and total invariance under zeroing and single-row recomputation. If every changed gate/up row has a changed expert load, record association only. Count-only mediation requires all and back to match opposite and own across 40 hidden states and all A-D scores, independently of whether zero alone suffices. A single miss defeats exactness. Report winner sets, ties and four-logit equality separately.",
    "layer0": "Full sufficiency of first-layer replacement requires zero alone to recover opposite four logits in both directions on every list. Separately test for a nonzero change in any choice (including ties) for zero versus native with peers evolving freely, later versus all with peer counts fixed. Test residual schedule effect using later versus native. Report per-list direction average, exact D margin and D wins. Require all four 24-list means and 100000-draw stratified lower 0.025/2048 quantile positive on each 96-list cohort. No monotonicity presumed.",
    "stability": "The alone estimate is an implementation control, not a ground truth decoder. Report D wins, D margins versus the strongest rival and D loss standard minus double fused under each native and alone context. Test positive D loss in both metrics by the same paired criterion. Evaluate correction and transfer on new lists separately.",
}


def contract(ref):
    check(ref["plan"] == lab_plan.digest(parent.RULES), "wrong parent")
    check(ref["seed"] in parent.p.SEEDS and ref["job"] in range(3), "shard")
    check(ref["blocks"] == list(range(ref["job"], 48, 3)), "wrong blocks")
    return {
        "protocol": lab_plan.digest(RULES),
        "parent": lab_plan.digest(ref),
        "seed": ref["seed"],
        "job": ref["job"],
        "blocks": ref["blocks"],
    }
