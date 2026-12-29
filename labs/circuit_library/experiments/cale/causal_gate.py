"""Separate gated recurrent outputs from output gates and the source from receiver inputs."""

from experiments.cale import causal_weight as weight
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "gate-10"
SEED = 280049
PARTS = ("both", "core", "gate", "prefix", "receiver")
ARMS = (
    "base",
    "question",
    "ignored",
    *(
        f"{v}-{k}-{site}"
        for v in ("hold", "send")
        for k in ("set", "one")
        for site in PARTS
    ),
    "noop",
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "arms": list(ARMS),
    "source": "Question-state interchange at 19. Projection input from fixed value heads at 21, option and later positions only. Same bilingual prompts as the previous confirmation with 48 fresh lists; options rotated and record IDs crossed with indices.",
    "parts": "Both swaps the recurrent output and gate at input to gated RMSNorm. Core changes only the recurrent output, gate only the output-gate argument. Prefix and receiver change the 21st-index linear attention input at positions before or starting with first option value. For every arm restore all unrelated head outputs and positions before out_proj.",
    "criterion": "Test selected four and leading head separately. Per language and block/send, paired mean paired-list CI lower >0 for joint effect minus absolute unused ID effect, core minus gate, prefix minus receiver. Require raw core and prefix effect positive in both directions and both panels; each at least half joint mean in each panel. Baseline native preference must be positive. Claims specific to tested interventions only.",
    "bootstrap": "10000 stratified paired list resamples. Require all contrasts, directions, languages for joint preference. Never equate untested pathways with zero.",
}


def rows():
    old = (
        weight.heads.rows("test")
        + weight.heads.rows("fit")
        + weight.items()
        + weight.order.items()
    )
    seen = {tuple(sorted(r["options"])) for r in old}
    for seed in range(280041, 280046):
        seen.update(tuple(sorted(r["options"])) for r in weight.order.items(seed))
    data = weight.heads.rows("test", seed=SEED)
    check(not any(tuple(sorted(r["options"])) in seen for r in data), "list overlap")
    return data


def contract():
    return RULES | {"rows": lab_plan.digest(rows())}
