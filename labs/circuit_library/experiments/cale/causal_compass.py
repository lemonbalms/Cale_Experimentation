"""Cross left/right with rank 1/4, while measuring a possible left-count default."""

from experiments.cale import causal_roleprobe as probe
from experiments.cale import preflight

NAME = "compass-75"
SEED = 280120
weight = probe.weight
project = probe.project
ARMS = probe.ARMS
BATCH = 24
FORMS = {
    "original": "목록의 @에서",
    "count": "목록의 @부터 세어",
    "edge": "목록의 @ 끝부터",
    "order": "맨 @부터 순서대로 세어",
    "when": "목록을 @부터 세었을 때",
    "four": "네 수를 @ 끝에서부터 차례로 셀 때",
}
ENDINGS = ("find", "choose")
RULES = {
    "model": preflight.REVISION,
    "heads": weight.LOCK,
    "seed": SEED,
    "arms": list(ARMS),
    "templates": FORMS,
    "design": "New 48 lists. Six Korean phrasings, each with two endings. Same list and options in every comparison. In each quartet change just a single left/right token and/or a single rank digit 1/4, verified at token level. A-D strict, ties fail. Unedited forward with duplicate. Do not select lists by answers.",
    "control": "Original phrase: test strict left-count pattern (right reversed and left correct on the same list) above true four-way correctness and above the opposite, right-count pattern. Require positive mean in each panel and paired 95% lower bound with 10000 stratified draws in each ending. This tests output predictions, not how internally represented.",
    "screen": "At each side require margins positive and strict rate over 25% for BOTH ranks, both correct rate over 25%, correct pair above reversed pair. Each ending, paired 99.5833% intervals (12 comparisons, forms x sides), both panels positive. For full directional support additionally require strict four-way joint above 1/16 at same threshold. Record all counts. First fully eligible form in declared order is the primary candidate for independent intervention. If no such form, use first eligible side with priority to right over left then declared order. Any finding limited to the supported side. If none pass, do not claim correct role transfer. Test rank sensitivity of systematic errors separately.",
}


def item(r, form, left, k):
    row = probe.ranked(r, k)
    side = "왼쪽" if left else "오른쪽"
    prefix = FORMS[form].replace("@", side)
    text = row["question"].replace("목록의 오른쪽에서", prefix)
    a, b = (row["mirror"], row["gold"]) if left else (row["gold"], row["mirror"])
    return row | {
        "id": f"{row['id']}-{form}-{'L' if left else 'R'}",
        "form": form,
        "left": left,
        "gold": a,
        "slot": a,
        "letter": row["letters"][a],
        "mirror": b,
        "matched": row["options"][a],
        "question": text,
    }


def fresh(seed, name, forms):
    return [
        item(r, form, left, k)
        for r in probe.design.fresh(seed, name)
        if r["style"] % 2 == 0
        for form in forms
        for left in (False, True)
        for k in probe.RANKS
    ]


def rows():
    return fresh(SEED, "compass", FORMS)


def contract():
    return probe.design.seal(rows(), RULES)
