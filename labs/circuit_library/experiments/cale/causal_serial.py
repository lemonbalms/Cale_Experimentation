"""Causal test of the route through final-token attention outputs at 31 and 38."""

from experiments.cale import causal_recenter as recent
from experiments.cale import lab_plan, preflight

NAME = "serial-46"
SEED = 280087
weight = recent.weight
project = recent.project
FORMS = project.FORMS

STIM = ("stim", "block31", "block38", "blockboth", "fix38", "restore")
ARMS = (
    "base",
    "noop",
    *STIM,
    "random",
    "send31",
    "stop38",
    "via38",
    "no31via",
    "send38",
    "control31",
    "via_random",
)

RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "basis": project.LOCK,
    "arms": list(ARMS),
    "stimulus": "48 disjoint lists with four layouts as address-41; one fixed vector added at one physical final digit of L21 H30/31. Cycle target by layout and block, independent of gold and queried rank. Compare printed letter vs mean of others to fixed matched orthogonal control from address-41, both candidates and distractors. For switched candidate labels compare actual vs default. Never replace the question. Original >25% correct and positive correct minus rival per layout.",
    "clamps": "Change only attention output at last true prompt token. block31 and/or block38 set output to clean during stimulation, restore both to stimulated. fix38 blocks 31 and replays stimulated 38. In clean run send31 transfers stimulated 31, stop38 also resets 38 to clean. via38 transfers 38 output caused by send31 into a clean run. send38 transfers stimulated 38. no31via transfers 38 induced with final 31 blocked. Other positions and layers unconstrained.",
    "controls": "Record input and output variation at attention 38. Matched Gaussian at 31 on clean replaces the send31 direction with a random orthogonal change. Transfer its 38 output on clean. Both matched norms within 3% per example. Demand exact score replay. No claim of a direct edge; intervening layers may relay.",
    "tests": "Per language require positive total, total above absolute random, total minus block31, total minus block38, send31 above absolute matched control31, and send38. To support serial mediation also require fix38 minus block31, send31 minus stop38 and via38 above absolute via_random, all positive, and observed changes at input and output of 38 when sending 31. Independently test residual via 38 with 31 held clean (no31via and block31 minus blockboth), and 31 with 38 held clean (stop38 and block38 minus blockboth). Positive requires paired 95% lower >0 on 10000 list draws stratified by template, positive means each template, rank and layout in both languages. Report all effects even when a condition fails. Check sign of stimulus vs matched control at every site and on candidates, distractors and changed printed letters separately.",
}


def rows():
    data = project.fit.fresh(SEED, *recent.fit.HISTORY, recent.fit.SEED, recent.SEED)
    for x in data:
        x["target"] = (x["block"] // 4 + FORMS.index(x["form"])) % 4
    return data


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest([data, [project.fit.factor.render(r) for r in data]])
    }
