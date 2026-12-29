"""Predeclare the token-wise direction versus magnitude swap at layer 21."""

from experiments.cale import causal_bearing as prior
from experiments.cale import lab_plan
from experiments.cale import paired_phrases as prompts
from experiments.cale.causal_stats import check

NAME = "tokmix-125"
SEED = 280185
FRAMES = prior.FRAMES
BATCH = prior.BATCH
FIRST = prior.FIRST
SITES = prior.SITES
ROT = prior.ROT
FORWARD = ("via", "all", "sum", "turn", "angle", "profile")
BACK = ("undo_angle", "undo_profile")
DIRECT = ("to_angle", "to_profile")
EDITS = FORWARD + BACK + DIRECT
UNSIGNED = ("closer_angle", "closer_profile")
TESTS = EDITS + UNSIGNED
MULTIPLICITY = 4 * len(TESTS)
ARMS = (
    "base",
    "noop",
    "replay",
    "rebuild",
    "restore_angle",
    "restore_profile",
) + tuple(
    k + s
    for k in EDITS
    for s in (("", "_rot1", "_rot2") if k not in DIRECT else ("_rot1", "_rot2"))
)
START = (
    {k: "base" for k in FORWARD}
    | {k: "via" for k in BACK}
    | {"to_angle": "profile", "to_profile": "angle"}
)
TARGET = {k: k for k in EDITS} | {"to_angle": "angle", "to_profile": "profile"}
MAX_ERROR = 0.05
FINGERPRINTS = {
    280185: (
        "1a49f0cd36fab75a6c84fcbd8127d0aa2f9d786ef975a5f0572d84d8414ce037",
        "3031d35d6df8344eeac9d4bafd056c480dfdade1dff111c4ffa338e2f713d595",
    ),
    280186: (
        "432344debee79bdfe955d9b6543962a43d32b00d5b96044973560ab8ff9cbaba",
        "52dc5eaab7843b11bd6699b3962c51e68e9972ff3a5c2c8e7629321948a72501",
    ),
}
RULES = {
    "seed": SEED,
    "model": prior.RULES["model"],
    "frames": list(FRAMES),
    "batch": BATCH,
    "early": list(FIRST),
    "arms": list(ARMS),
    "start": START,
    "target": TARGET,
    "max_token_error": MAX_ERROR,
    "design": "Disjoint unfiltered cohorts 280185 and 280186. L19 exchange list and choices jointly or separately. As in 123, send only L21 choice effects V (joint), A (sum of individual deltas), T (V with global norm A) into an otherwise intact baseline. For each of 24 choice tokens cross direction and length: angle=V direction with A length, profile=A direction with V length. Report A regardless of success. Paired zero vectors stay zero, one-sided zero is undefined and stops the run. Compute in float64 and round once per edit to BF16. Stop on per-token relative error above the cap. Log per-token lengths, cosines and realized errors.",
    "undo": "From V replace direction only (undo_angle equals profile) or length only (undo_profile equals angle). Use unrounded factors for each condition. Restore V from each edited factor pair before rounding; verify recomposed states against V through L39 and output scores. Preserve replay, no-op and reset to baseline. No claims about natural path necessity.",
    "control": "Two signed permutations preserving realized displacement length per token for each edit from the recorded start. Direct comparisons from profile to angle and vice versa share exact endpoints with the corresponding forward arms. For each endpoint assess signed movement to donor, and separately reduction in absolute error relative to V. For undo measure loss versus V, compare its two controls from V.",
    "endpoints": prior.RULES["endpoints"],
    "decision": "At each phrasing, require all and via strict for transfer. Report T separately and require strict T for conditional attribution. Strict requires the joint score and winner tests plus a strict witness in both panels of 24, two endings, both particles and all rotations. For undo require strict V exchange, both answers returning to baseline and controls retaining V. For dominance require strict all, V, T and the candidate, direct signed and fidelity contrasts passing both endpoints and common candidate/V witnesses in both panels. For a reversible component require strict all,V,T,candidate,undo and a shared candidate/V/undo witness per panel. Distinguish transfer, dominance and reversal. Each claim must replicate separately in both studies. No equivalence conclusion from failure.",
}


def rows():
    return prompts.make(SEED, FRAMES)


def contract_for(data, rules):
    text, ids = FINGERPRINTS[rules["seed"]]
    check(lab_plan.digest([prompts.render(r) for r in data]) == text, "prompt drift")
    return rules | {"rows": lab_plan.digest(data), "input_ids": ids, "sites": SITES}


def contract():
    return contract_for(rows(), RULES)
