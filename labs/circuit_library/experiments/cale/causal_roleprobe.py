"""Does a right rank of one vs four select opposite endpoints on the same list?"""

from experiments.cale import causal_conduit as design
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "roleprobe-74"
SEED = 280119
weight = design.weight
project = design.project
ARMS = ("base", "noop")
RANKS = (1, 4)
STYLES = ("find_original", "find_omit", "choose_original", "choose_omit")
BASELINE = "Same 48 lists for all four Korean phrasings (two endings x noun retained or removed), right rank 1 vs 4. Each pair differs at the single ordinal digit, token 28, same numbers, layout, lengths and other tokens. Rightmost correct for 1, leftmost for 4. Score A-D only, ties fail. Strict joint correct on both questions, both reversed, and preference for one fixed endpoint reported. Require positive gold-minus-other endpoint margin and strict accuracy over 25% at each rank, plus paired joint accuracy over 25% (conservative reference for choosing a random endpoint twice), plus correct minus reversed pair rate positive. Paired list bootstrap, 10000 resamples within 24-layout panels, 98.75% intervals over four styles. Positive lower bounds and both panel means for each criterion. No pooling or selecting correct items."
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "heads": weight.LOCK,
    "arms": list(ARMS),
    "design": BASELINE,
    "decision": "Only interpret causal cross-rank role generalization in new data for a prefix condition meeting all criteria at BOTH endings. Otherwise report failure of baseline separation. Seek other wording if neither passes. Report strict outcomes and signed ordinal sensitivity at every style even if failed. No inference of mechanism from this experiment.",
}


def ranked(r, k):
    check(k in RANKS and r["question"].count("1번째") == 1, "rank")
    values, options = r["list"], r["options"]
    gold = options.index(values[-k])
    mirror = options.index(values[k - 1])
    return r | {
        "id": f"{r['id']}-r{k}",
        "k": k,
        "index": k,
        "gold": gold,
        "slot": gold,
        "mirror": mirror,
        "matched": options[gold],
        "letter": "ABCD"[gold],
        "candidate": [n in (values[0], values[-1]) for n in options],
        "question": r["question"].replace("1번째", f"{k}번째"),
    }


def fresh(seed, name):
    data = design.fresh(seed, name)
    if seed == SEED and name == "roleprobe":
        check(
            lab_plan.digest(data)
            == "9d67063e19594cf52fa5a954c37b6edf830870cdd24d36b1d4d6c090a5708797",
            "changed preflight",
        )
    return [ranked(r, k) for r in data for k in RANKS]


def rows():
    return fresh(SEED, "roleprobe")


def contract():
    return design.seal(rows(), RULES)
