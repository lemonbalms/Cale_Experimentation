"""Which minimal Korean phrase changes directional behavior?"""

import itertools
import random

from experiments.cale import causal_mirror as prior
from experiments.cale import causal_natural_lock as key
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "wordparts-48"
SEED = 280089
weight = prior.weight
project = prior.project
ARMS = ("base", "noop")
PARTS = ("prefix", "count", "request")
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "basis": project.LOCK,
    "calibration": key.CENTER,
    "arms": list(ARMS),
    "parts": list(PARTS),
    "design": "Independent 48 lists, balanced 24 option permutations in each half. Korean only. Within each list cross 3 binary phrase choices, left/right and literal ordinal 1/2. Cell 0 is A, cell 7 B from mirror-47. Exact original scores plus sham. Record K15 angle at first option digit and fixed English-axis projections at the four final digits of L21 H30/31. No internal edit.",
    "tests": "First ordinal primary. Repeat the mirror-47 behavioral signature on independent lists. For each A to B factor, change in target-minus-mirror logit averaged over the other two factors and computed separately on right and across sides. Define damage as old minus new. Require 95% paired-list lower above zero and both panels positive. Use Bonferroni intervals for 6 main tests. For a dominant unconditional factor additionally require all four conditional mean changes positive, damage exceeding each other absolute per-list marginal with positive lower bound (unadjusted comparisons labeled exploratory). Report individual cells, single changes at both endpoints and interactions, rank 2 as secondary. Internal quantities are descriptive, not evidence of mediation. Same 10000 paired draws as recenter-45.",
}


def phrase(code, left, index):
    prefix = "목록의 " if code & 1 else ""
    side = "왼쪽" if left else "오른쪽"
    how = "에서" if code & 2 else "부터 세어"
    end = "숫자를 찾으세요." if code & 4 else "수를 골라 주세요."
    return f"{prefix}{side}{how} {index}번째 {end}"


def rows():
    recent = prior.prior.recent
    raw = recent.fit.fresh(
        SEED, recent.fit.SEED, recent.SEED, prior.prior.SEED, prior.SEED
    )
    rng = random.Random(SEED)
    perms = []
    for _ in range(2):
        pool = list(itertools.permutations(range(4)))
        rng.shuffle(pool)
        perms.extend(pool)
    result = []
    for r in raw[::16]:
        if r["lang"] != "ko":
            continue
        seq = r["list"]
        n = r["block"]
        opts = [seq[i] for i in perms[n]]
        for left in (False, True):
            for code in range(8):
                for k in (1, 2):
                    parts = r["question"].splitlines()
                    parts[1] = phrase(code, left, k)
                    answer = seq[k - 1 if left else -k]
                    alt = seq[-k if left else k - 1]
                    result.append(
                        dict(
                            r,
                            id=f"wordparts-{n}-{int(left)}-{code}-{k}",
                            form=prior.FORMS[code % 4],
                            k=k,
                            index=k,
                            left=left,
                            style=code,
                            options=opts,
                            gold=opts.index(answer),
                            slot=opts.index(answer),
                            matched=answer,
                            mirror=opts.index(alt),
                            candidate=[x in seq[-2:] for x in opts],
                            question="\n".join(parts),
                        )
                    )
    check(len(result) == 1536 == len({v["id"] for v in result}), "bad list count")
    return result


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest([data, [project.fit.factor.render(r) for r in data]])
    }
