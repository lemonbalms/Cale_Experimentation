"""Prespecified module families in layers 20--23 and their residual bypass."""

from experiments.cale import causal_crosscue as prior
from experiments.cale import causal_dose as sweep
from experiments.cale import causal_dosepath as path

NAME = "families-102"
SEED = 280155
weight = prior.weight
project = prior.project
BATCH = 4
LEAD = path.LEAD
TARGETS = ["even_D", "odd_R"]
PARENTS = {
    "dosepath-100": "71bd0e7cfb9fbe81424e7935b73b96827a9b3b5ec38a51c338db3636708466d5",
    "pathcheck-101": "74d6d9986a3745e4a3b2424c296d79596df585efd63bd19fcc32b239c7b0bf21",
}
GROUPS = ("attn", "moe", "both")
CELLS = tuple(kind + str(i) for i in range(20, 24) for kind in GROUPS[:2])
RELAY = tuple(k + "_" + s for k in (LEAD, "via") for s in sweep.SIGNS)
FIXED = tuple(k + "_" + t for k in RELAY for t in ("a", "b"))
START = (
    *(g + "_" + s + c for g in GROUPS for s in sweep.SIGNS for c in ("", "_a", "_b")),
    "reopen_plus",
    "reopen_minus",
)
ARMS = ("base", "noop", *RELAY, *FIXED, *START)
CONTROLS = (
    *FIXED,
    *(
        cell + "_" + g + "_" + s + "_" + tag
        for cell in CELLS
        for g in (cell[:-2], "both")
        for s in sweep.SIGNS
        for tag in ("a", "b")
    ),
)
RULES = {k: prior.RULES[k] for k in ("model", "fit", "basis")} | {
    "seed": SEED,
    "tokens": prior.fit.HASHES[SEED],
    "arms": list(ARMS),
    "dose": LEAD,
    "targets": TARGETS,
    "parents": PARENTS,
    "design": "Repeat signed L19 edits, send only L23 option+tail (37 tokens) to clean. Dynamically replace the full attention write, full combined MoE write or both from layers 20-23 with their clean values at those same 37 tokens. Each write includes its own input-dependent hyper-connection injection weights on all four streams, before residual addition. Preserve each branch's incoming state and check exact reconstruction against unhooked additions before patching. Recompute downstream normally. The both condition leaves the direct residual path at those tokens, including rounding. Reopen each clamp by restoring natural signed outputs at every site and check exact states and scores. Reopening is a replay control, not independent causal sufficiency.",
    "controls": "Source and relay have paired rotation controls. Each local clamp is controlled by two trajectories; at every hook rotate the realized post-addition change from the actual clamped branch by 257 or 911 channels within tokens and apply that direction to the corresponding control arm at its own current background. Match actual per-input BF16 edit norms within 3% at every site. No independent claim for individual layers, experts or parameters.",
    "tests": "Use same within-list particle average, same 24-list panels and 10000 paired draws. For each eligible component require positive signed source, via, and via minus clamped value, each exceeding absolute rotation contrasts on both endings in both trials. Ten claims across two possible components: three family loss comparisons, attention over MoE, MoE over attention. For either superiority claim require respective family and greater loss than the alternative, also above both absolute corresponding between-control differences. Both panel means and two-sided 99.5% interval lower bound must exceed zero. Report joint residuals without inferring redundancy or synergy by a null. All unpooled per-particle results descriptive.",
}


def rows():
    return prior.fit.fresh(SEED)


def contract():
    return prior.fit.prior.screen.design.seal(rows(), RULES)
