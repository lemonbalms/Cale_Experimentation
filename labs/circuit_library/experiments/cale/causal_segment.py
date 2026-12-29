"""Same rendered Korean question, noncanonical versus canonical token boundaries."""

import itertools
import random

from experiments.cale import causal_wordparts as prior
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "segment-49"
SEED = 280090
weight = prior.weight
project = prior.project
FORMS = prior.prior.FORMS
MODES = ("native", "split", "prefix", "suffix")
ARMS = ("base", "noop", "full", "axis", "random", "remainder", "restore")
RULES = {
    "model": preflight.REVISION,
    "seed": SEED,
    "selection": weight.LOCK,
    "basis": project.LOCK,
    "arms": list(ARMS),
    "design": "48 new Korean lists. Keep wording B, all input text and option order identical within a question. Compare natural IDs with same text decoded after splitting the single space-prefixed direction token before the final syllable. Both controls add one token: split the noun meaning list or the following particle. Require equal target/option positions among all three longer encodings and exact UTF-8 decode including chat template; same original ranks and both sides. Noncanonical token sequences are diagnostic. All permutations once within each half.",
    "primary": "Right rank 1. Require native mirror signature (strict mirror above 50%, mirror above target) and improvement in target minus mirror and strict correct rate over native AND both same-length controls. Each contrast paired over lists, 10000 stratified draws, lower 95% >0 plus positive means in both panels. Require improvement in right minus left gain for direction specificity using logits, report both sides and rank 2 separately. Separate left accuracy loss. Never treat a positive effect on one control alone as direction specificity.",
    "path": "For each matched pair send only preprojection H30 and H31 at all four final digits of L21. In split receive prefix control; prefix and suffix receive split; native receives split as length-confounded diagnostic. Also send fixed English basis-36 component or complement. Compare to a norm-matched orthogonal random direction (<3% after BF16). Restore using both and require equality to full. To support causal amplification for right rank 1 require behavior above, positive full, axis, full minus remainder, and axis above absolute random for both controls and reverse. Report native separately. No claim of natural tokenizer recommendation.",
}


def pieces(left, mode):
    side = " 왼쪽" if left else " 오른쪽"
    return [
        *(("목", "록") if mode == "prefix" else ("목록",)),
        "의",
        *((side[:-1], "쪽") if mode == "split" else (side,)),
        *(("에", "서") if mode == "suffix" else ("에서",)),
    ]


def rows(seed=SEED):
    raw = project.fit.fresh(seed, *range(280077, seed))
    rng = random.Random(seed)
    perms = []
    for _ in range(2):
        pool = list(itertools.permutations(range(4)))
        rng.shuffle(pool)
        perms.extend(pool)
    data = []
    for r in raw[::8]:
        if r["lang"] != "ko":
            continue
        n = r["block"]
        seq = r["list"]
        opts = [seq[j] for j in perms[n]]
        for left in (False, True):
            for mode, form in zip(MODES, FORMS, strict=True):
                for k in (1, 2):
                    parts = r["question"].splitlines()
                    parts[1] = prior.phrase(7, left, k)
                    answer = seq[k - 1 if left else -k]
                    alt = seq[-k if left else k - 1]
                    data.append(
                        dict(
                            r,
                            id=f"segment-{n}-{int(left)}-{mode}-{k}",
                            k=k,
                            index=k,
                            left=left,
                            style=mode,
                            form=form,
                            options=opts,
                            gold=opts.index(answer),
                            slot=opts.index(answer),
                            matched=answer,
                            mirror=opts.index(alt),
                            candidate=[x in seq[-2:] for x in opts],
                            question="\n".join(parts),
                            pieces=pieces(left, mode),
                        )
                    )
    check(len(data) == 768 == len({r["id"] for r in data}), "missing grid")
    return data


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest([data, [project.fit.factor.render(r) for r in data]])
    }
