"""Matched-item controls for ordinal selection, chosen using only calibration accuracy."""

import random

from experiments.cale import causal_gate as gate
from experiments.cale import causal_weight as weight
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "difficulty-11"
SEED = 280050
LOCK = weight.LOCK
CONTROLS = ("sum", "nearest", "reverse", "mod7")
TASKS = ("index", *CONTROLS)
ARMS = weight.ARMS
subsets = weight.subsets
order = weight.order
heads = weight.heads
RULES = {
    "revision": preflight.REVISION,
    "seed": SEED,
    "heads": LOCK,
    "arms": list(ARMS),
    "design": "Same four two-digit values, shuffled choices and correct answer per query. Alternate ordinal from right versus digit sum, nearest number, reversed number and unique remainder mod 7. Four positions and answer labels balanced. 24 calibration lists and 48 new test lists, two queries per list in English and Korean.",
    "selection": "Before confirmation, minimize worst absolute difference from ordinal base accuracy on 24 lists across languages, then mean absolute difference, then controls order. Eligible controls require > chance calibration accuracy in each language, else record no eligible control and use nearest descriptively. No substitution.",
    "match": "Test separation only if unmodified accuracy on both tasks is >25% and within 10 percentage points per language on new lists. Report failure if match fails.",
    "primary": "Four fixed head blocks. Ordinal minus comparison loss of gold minus mean distractor margin must have lower 95% bound >0 vs raw, control-four adjusted and equal-weight-norm adjusted in both languages. Require positive raw effects in each panel and net fewer correct on ordinal after deletion. Head 31 secondary only.",
    "draws": "Two panels of 24 lists. 10000 stratified paired bootstrap draws for confirmation. Secondary analysis limited to paired items where both unmodified answers were correct.",
}


def build():
    rng = random.Random(SEED)
    old = {tuple(sorted(r["options"])) for r in gate.rows() + weight.items()}
    for seed in range(280038, 280048):
        old.update(tuple(sorted(r["options"])) for r in order.items(seed))
    rows = []
    for block in range(72):
        while True:
            v = rng.sample(range(11, 99), 4)
            if any(x % 10 == 0 or x % 10 == x // 10 for x in v):
                continue
            if len({x % 7 for x in v}) < 4 or len({x // 10 + x % 10 for x in v}) < 4:
                continue
            if min(abs(a - b) for a in v for b in v if a != b) < 5:
                continue
            if any(int(str(x)[::-1]) in v for x in v):
                continue
            key = tuple(sorted(map(str, v)))
            if key not in old:
                old.add(key)
                break
        options = [""] * 4
        k1 = block % 4 + 1
        k2 = (k1 - 1 + 1 + block // 4 % 3) % 4 + 1
        a = (block // 4 + 3 * block) % 4
        b = (a + 1 + block // 4 % 3) % 4
        for n, pos in zip(
            [k1, k2, *rng.sample(sorted(set(range(1, 5)) - {k1, k2}), 2)],
            [a, b, *rng.sample(sorted(set(range(4)) - {a, b}), 2)],
            strict=True,
        ):
            options[pos] = str(v[-n])
        for j, k in enumerate((k1, k2)):
            y = v[-k]
            anchors = [
                n
                for n in range(10, 100)
                if 2 <= abs(n - y) <= 10
                and all(abs(n - y) < abs(n - u) for u in v if u != y)
            ]
            at = rng.choice(anchors)
            total = y // 10 + y % 10
            rev = int(str(y)[::-1])
            expressions = {
                "index": (
                    f"Count from the right starting at 1. Which is item {k}?",
                    f"오른쪽부터 1로 세면 {k}번째 수는 무엇인가요?",
                ),
                "sum": (
                    f"Which number has a digit sum of {total}?",
                    f"두 자리 숫자의 각 자리 합이 {total}인 수는 무엇인가요?",
                ),
                "nearest": (
                    f"Which number is closest to {at}?",
                    f"{at}에 가장 가까운 수는 무엇인가요?",
                ),
                "reverse": (
                    f"Which number gives {rev} when its digits are reversed?",
                    f"숫자 두 자리의 순서를 뒤집으면 {rev}이 되는 수는 무엇인가요?",
                ),
                "mod7": (
                    f"Which number has remainder {y % 7} when divided by 7?",
                    f"7로 나누면 나머지가 {y % 7}인 수는 무엇인가요?",
                ),
            }
            for lang in ("en", "ko"):
                for group, (en, ko) in expressions.items():
                    question = (en if lang == "en" else ko) + f"\n{v}"
                    rows.append(
                        {
                            "id": f"d-{block:02}-{j}-{lang}-{group}",
                            "block": block,
                            "group": group,
                            "lang": lang,
                            "question": question,
                            "gold": (a, b)[j],
                            "options": options,
                            "list": v,
                            "k": k,
                            "anchor": at,
                        }
                    )
    return rows


def contract():
    return RULES | {"items": lab_plan.digest(build())}


def items(phase, selected=None):
    if phase == "fit":
        return [r for r in build() if r["block"] < 24]
    check(phase == "test" and selected in CONTROLS, "invalid test control")
    return [
        r for r in build() if r["block"] >= 24 and r["group"] in ("index", selected)
    ]
