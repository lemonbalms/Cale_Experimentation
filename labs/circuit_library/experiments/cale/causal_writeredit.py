"""Counterfactual weight ablation of a preselected writer and downstream mediation."""

from experiments.cale import causal_crosscue as prior

NAME = "writeredit-106"
SEED = 280160
BATCH = 4
weight = prior.weight
project = prior.project
NOMINEE = {
    "location": [18, 24],
    "margin": 0.017419776754491443,
    "eligible": True,
    "controls": [12, 16],
    "norms": [14.664962016721864, 14.647286336953442, 14.578615266567706],
}
PARENTS = {
    "originscan-104": "3e5d4d6443d3b8bca9cd7ec6fd68a00126f2e52e3a00375e4b6c73184d88788a",
    "origincheck-105": "fca9d7518a18855266f93355854777db58153fb2bfce91c38ab38801d9a5235c",
}
LAYER, HEAD = NOMINEE["location"]
GROUPS = ("erase", "ctrl1", "ctrl2")
ARMS = (
    "base",
    "noop",
    "restore",
    *GROUPS,
    *("via_" + k for k in GROUPS),
    *("cut_" + k for k in GROUPS),
    "replay",
)
RULES = {k: prior.RULES[k] for k in ("model", "fit", "basis")} | {
    "seed": SEED,
    "tokens": prior.fit.HASHES[SEED],
    "arms": list(ARMS),
    "parents": PARENTS,
    "writer": NOMINEE,
    "design": "Use a temporary projection matrix for the confirmed attention head from originscan-104 and origincheck-105, zero only its output columns at all tokens in a whole forward pass. Never alter the checkpoint. Restore a separately saved column block, require exact hidden states and final A-D logits. Independently ablate each of the two closest other heads by same-layer column Frobenius norm, equal dimensions and actual norm difference under 1%.",
    "transport": "At L19 after the candidate edit, transplant its 43 list+option states into a clean pass (via) or reset those sites on the edited pass (cut). Repeat for both matched heads. Replay removed signal and verify the full edited state and scores. Use native particle pairs on R1 plus three other receivers. No item filtering.",
    "analysis": "Primary measures are changes of 부터 minus 에서 on (i) L19 projection of list+option states onto fixed mu divided by squared norm and (ii) physical last minus first at final readout. Use mean-by-list signed reduction under erase for R1, against zero and absolute losses of each matched removal, with positive baseline contrast. For each measure separately test selective loss, requiring the corresponding primary and R1 reduction above the mean absolute loss at three other receivers as well as both matched controls on this same contrast. Fifth claim requires both primary effects and positive via and erase-minus-cut losses over both absolute matched controls for final readout. Report the raw individual outcomes and all A-D positions. Intervals 99% two-sided (5 hypotheses), 10000 paired stratified bootstrap resamples, require positive lower bounds and both panels in both endings on both cohorts. No identification of storage from a selective activation effect alone. Negative result defers the single-head hypothesis.",
}


def rows():
    return prior.fit.fresh(SEED)


def contract():
    return prior.fit.prior.screen.design.seal(rows(), RULES)
