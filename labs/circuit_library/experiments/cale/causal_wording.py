"""Held-out templates and a new list length, with the unchanged key direction."""

import random

from experiments.cale import causal_natural as p
from experiments.cale import causal_natural_lock as lock

NAME = "wording-24"
SEED = 280064
weight = p.weight
ARMS = p.ARMS
FORMS = p.FORMS
RULES = p.RULES | {
    "seed": SEED,
    "center": lock.CENTER,
    "design": "Repeat the exact natural-23 decision procedure with no recalibration on 48 disjoint list pairs, two entirely new wording templates in each language including ordinal words, lengths 4 and 6. Insert another distractor with unique tens digit in front of each long list. Both order and identical-target copy questions use the new wording.",
}


def rows():
    rng = random.Random(SEED)
    result = []
    added = {}
    for row in p.inputs(SEED, p.SEED):
        seq = row["list"]
        n = row["block"]
        if len(seq) == 5:
            if n not in added:
                added[n] = rng.choice(
                    [i for i in range(10, 100) if i // 10 not in {x // 10 for x in seq}]
                )
            seq = [added[n], *seq]
        lines = row["question"].splitlines()
        lines[2] = lines[2].replace(str(row["list"]), str(seq))
        r = row["k"]
        num = seq[-r]
        ko = ("첫", "두")[r - 1]
        en = ("first", "second")[r - 1]
        orders = {
            "ko": (
                f"목록의 오른쪽부터 세어 {ko} 번째 수를 찾아주세요.",
                f"이 나열에서 끝에서 {ko} 번째인 값은 무엇입니까?",
            ),
            "en": (
                f"Reading from right to left, select the {en} number.",
                f"What is the {en} number counting back from the end of this sequence?",
            ),
        }
        copies = {
            "ko": (
                f"숫자 {num}에 해당하는 보기를 찾아주세요.",
                f"다음 보기 중 어느 것이 {num}과 일치합니까?"
                if num % 10 in (0, 1, 3, 6, 7, 8)
                else f"다음 보기 중 어느 것이 {num}와 일치합니까?",
            ),
            "en": (
                f"Find the answer displaying {num}.",
                f"Choose the option identical to {num}.",
            ),
        }
        lines[1] = (orders if row["form"].endswith("order") else copies)[row["lang"]][
            row["panel"]
        ]
        result.append(
            dict(row, list=seq, id="words-" + row["id"], question="\n".join(lines))
        )
    return result


def contract():
    return RULES | {
        "fit_rows": p.digest(p.axis.fit_rows()),
        "test_rows": p.digest(rows()),
    }
