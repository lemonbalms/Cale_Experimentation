"""Factor the L38 terminal-state effect into L39 skip and gated-attention writes."""

from experiments.cale import causal_ramp as prior
from experiments.cale import lab_plan
from experiments.cale import paired_phrases as prompts
from experiments.cale.causal_stats import check

NAME = "bypass-131"
SEED = 280194
FRAMES = prior.FRAMES
BATCH = prior.BATCH
FIRST = prior.FIRST
MIDDLE = prior.MIDDLE
ROT = prior.ROT
SITES = prior.SITES
FORWARD = ("via", "all", "last", "skip", "attn")
BACK = ("cut", "rskip", "rattn")
UNDO = {
    "undo_skip": ("last", "attn"),
    "undo_attn": ("last", "skip"),
    "rundo_skip": ("cut", "rattn"),
    "rundo_attn": ("cut", "rskip"),
}
EDITS = FORWARD + BACK + tuple(UNDO)
DIFF = {
    tag + "over_" + k: (tag + k, tag + other)
    for tag in ("", "r")
    for k, other in (("skip", "attn"), ("attn", "skip"))
}
TESTS = EDITS + tuple(DIFF)
MULTIPLICITY = 4 * len(TESTS)
ORIGIN = {
    k + s: v
    for k, v in {"skip": "base", "attn": "base", "rskip": "via", "rattn": "via"}.items()
    for s in ("", "_rot1", "_rot2")
}
ORIGIN.update({k + "_" + s: x for k, (x, _) in UNDO.items() for s in ROT})
ARMS = (
    MIDDLE
    + ("reset", "open", "last", "last_rot1", "last_rot2", "cut", "cut_rot1", "cut_rot2")
    + tuple(ORIGIN)
)
FINGERPRINTS = {
    280194: (
        "47a2acd722591fc5abb33275a755e6bda3101ba0b7c43cb17a283c3dea5c34fe",
        "f0f23c86951751f6337e2b84176d65266c4cfbb807bbc1fdb5619408bd1b3716",
    ),
    280195: (
        "a1f0b4614c8f60e9e05eee1f760f8631e0522f013cfe0c92ed095ca4f46a0e20",
        "baef04d86be1ab089a7630e70a2546ba2c0cc153d0de800dc4fdd71ddf9469fa",
    ),
}
RULES = {
    "seed": SEED,
    "model": prior.RULES["model"],
    "frames": list(FRAMES),
    "batch": BATCH,
    "early": list(FIRST),
    "middle": list(MIDDLE),
    "arms": list(ARMS),
    "edits": list(EDITS),
    "undo": {k: list(v) for k, v in UNDO.items()},
    "diff": {k: list(v) for k, v in DIFF.items()},
    "tests": list(TESTS),
    "multiplicity": MULTIPLICITY,
    "intervention": "New seeds 280194 and 280195. No filtering. Same L19 joint, L21 V and post-L38 last (base context, V terminal state) and cut (V context, base terminal state). At L39 immediately before the MLP, cross the additive hyper input R and the realized gated attention write A, including its learned injection weights. Within base context exchange one term with last. Within V context exchange one term with cut. Original R+A must reproduce native BF16 states before crossing. Recompute the full MoE and output from each hybrid. No direct logits edits.",
    "controls": "Exact replay and reset, exact prefix from each start and exact reassembly. For baseline and V, both single-branch effects start at the unmodified post-attention sum. To undo one term from last or cut use the opposite hybrid with matched controls from last or cut. Two signed permutations preserve per-token realized edit norm to relative 1e-9 for each start. Preserve both controls from L19, L21 and L38. Assess direct dominance of each term by its directed effect minus the other, subtracting the absolute difference of each paired control effect.",
    "endpoints": "Each frame: last minus first logit gap and signed choice (last +1, first -1, other/tie 0), positive baseline 부터 minus 에서, 에서 changes toward last, 부터 toward first. For forward take edited minus base. For reverse take V minus edited. Undo forward is last minus complement, undo reverse is complement minus cut. Require strictly positive raw effect and excess over each absolute control for each ending, particle and panel and a positive paired bootstrap lower bound rounded to ten decimals. 100000 draws stratified 24+24, seed 291953, tail .025/64 (16 tests x 2 frames x 2 endpoints).",
    "decision": "Strict list is the two-endings and two-particles exchange or restoration under both controls, each preserving its initial choice. Require strict all, V, last and cut, shared V/last/cut list per panel as before. For a branch require both branch directions to pass and strict common list on top of the L38 path per panel. Require both undo contrasts to pass and both complementary hybrids returning to their previous choices (base for last and V for cut) with all four undo controls retaining starting answers on that common list for reversible attribution. Direct dominance additionally requires both term differences passing. Report intersections including strict all separately. Same decision on independent cohort. No implication for other tasks, or for individual attention heads or weights.",
}


def rows():
    return prompts.make(SEED, FRAMES)


def contract_for(data, rules):
    text, ids = FINGERPRINTS[rules["seed"]]
    check(lab_plan.digest([prompts.render(r) for r in data]) == text, "prompt drift")
    return rules | {"rows": lab_plan.digest(data), "input_ids": ids, "sites": SITES}


def contract():
    return contract_for(rows(), RULES)
