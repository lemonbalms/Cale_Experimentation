"""Do independently chosen L21 output columns transmit the left-count response?"""

from experiments.cale import causal_conduit as design
from experiments.cale import causal_rolemap as mapping
from experiments.cale import preflight

NAME = "rankweight-78"
SEED = 280123
weight = mapping.weight
project = mapping.project
BATCH = 4
SETS = {"target": [31, 30, 29, 27], "control": [2, 25, 1, 13]}
CONDITIONS = ("target", "control", "scaled", "restore_w")
BRANCHES = ("native", "swap", "via", "cut")
ARMS = (
    "base",
    "noop",
    "send",
    "rotated",
    "both",
    "omit",
    "rot_both",
    "loss_both",
    "recover",
    *(c + "_" + k for c in CONDITIONS for k in BRANCHES),
    "rescue",
    "erase",
    "rescue_rot",
    "erase_rot",
)
RULES = {
    "model": preflight.REVISION,
    "heads": weight.LOCK,
    "arms": list(ARMS),
    "seed": SEED,
    "sets": SETS,
    "design": "Fresh 48 lists. Original phrase as rolemap-76, both sides and both endings. At all positions in L21 linear attention replace output projection by independent matrix copies: remove four 128-column blocks fixed by head-transfer-8, remove four controls, scale the control perturbation to match target Frobenius within 1%, restore full saved target block. Never mutate live weights. Replay every clean and manipulated route in restored condition and require identical A-D scores.",
    "reference": "Repeat left-count baseline and source as rolemap-76, both L23 choices + tail only (37 tokens) and complementary cut. Require positive effect and net over absolute 257-coordinate rotation for source and via, cut loss and cut loss minus absolute rotation on swap. Require strict simultaneous switches of left-count predictions above rotation for swap and via, each side and ending. Restore send exactly.",
    "weights": "Measure drop in native signed left-count gap (opposite of task gold on right), in L19 rank exchange effect, and in L23 via and cut loss with each matrix on its OWN background. For each of four tests require drop above zero and above the drop for BOTH controls, all 8 cells with paired 98.75% bounds and positive panel means. Require reference. Report strict task accuracy, matching left-count response and its change with no item selection. Do not infer storage or selectivity against other functions.",
    "rescue": "In native target ablation, restore only the 37 tokens at L23 to native intact and conversely put the damaged span on intact. Require signed recovery and damage and both over absolute matching rotations at paired 95% in all eight cells conditional on passing native weight dependence. 10000 paired draws within panels. No clean donor for source/relay tests with edited weights.",
}


def rows():
    return mapping.screen.fresh(SEED, "rankweight", [mapping.FORM])


def contract():
    return design.seal(rows(), RULES)
