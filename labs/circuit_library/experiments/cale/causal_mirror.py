"""Disentangle reversing the count direction from a synonymous template change."""

import itertools
import random

from experiments.cale import causal_serial as prior
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "mirror-47"
SEED = 280088
weight = prior.weight
project = prior.project
FORMS = prior.FORMS
DONORS = {"word": 2, "side": 4}
EDITS = ("full", "axis", "random", "key", "rotate", "via", "rest", "restore")
ARMS = ("base", "noop", *(k + "_" + d for d in DONORS for k in EDITS))
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "basis": project.LOCK,
    "arms": list(ARMS),
    "design": "Independent 48 lists in both languages; each has all four templates A right, B right, A left, B left and literal ordinals 1/2. A and B are the two new wordings of recenter-45. Left now counts literal 1/2, changing the target to the mirror. Same source, record ID, list prefix and displayed options. Two panels of 24, all 24 permutations exactly once per panel. Score answer letters in A-D order, also report unique winners by list position.",
    "primary": "Korean, index 1 from right. Replicate B choosing the mirror: B mirror logit above target and mirror strict win rate above half, A target logit above mirror and A accuracy above B. Each contrast needs 95% stratified paired-list lower above 0 plus positive means in both panels. Separately test A minus B right-vs-left sensitivity: average of correct minus mirror logits for right and left. Report same checks on English and rank 2 as secondary. No baseline screen on the failure being investigated.",
    "route": "Same list donor, flip wording or side separately. At layer 21 heads 30/31 send full change at all four final digits, only its fixed opposite-language projection, or a norm-matched orthogonal Gaussian control (joint <3%). Separately exchange only first displayed digit key 15; match a rotated key (<5% chord error), retain its downstream change along the fixed axis at all four final digits or everything except it, reassemble and verify exact scores. Observe base and key-edited four projections. No edited result is conditioned on a winner, gold or ordinal.",
    "tests": "For wording assess A to B and B to A separately. In recipient score target minus mirror in B, mirror minus target in A. Primary causal replication requires the mirrored failure above and positive full, axis and axis above absolute random in both directions. Key test separately requires positive key and key above absolute rotate. For key mediation additionally require positive via and key minus rest both directions. For side swaps in A use mirror minus target on each side; require original correct above chance and positive target gap. All tests paired over 48 lists, 10000 stratified draws, both panel means positive. Other settings descriptive.",
}


def question(g, b, left, index):
    return prior.recent.fit.prompt(
        g, b, 5 - index if left else index, "new_left" if left else "new_right"
    )


def rows():
    fit = prior.recent.fit
    raw = fit.fresh(SEED, fit.SEED, prior.recent.SEED, prior.SEED)
    rng = random.Random(SEED)
    perms = []
    for _ in range(2):
        pool = list(itertools.permutations(range(4)))
        rng.shuffle(pool)
        perms.extend(pool)
    data = []
    for x in raw[::16]:
        seq = x["list"]
        opts = [seq[i] for i in perms[x["block"]]]
        for j, form in enumerate(FORMS):
            left = j >= 2
            for k in (1, 2):
                g = x["lang"]
                wording = j % 2
                parts = x["question"].splitlines()
                parts[1] = question(g, wording, left, k)
                answer = seq[k - 1 if left else -k]
                rival = seq[-k if left else k - 1]
                slot = opts.index(answer)
                data.append(
                    dict(
                        x,
                        id=f"mirror-{x['block']}-{g}-{form}-{k}",
                        form=form,
                        k=k,
                        index=k,
                        style="B" if wording else "A",
                        left=left,
                        slot=slot,
                        matched=answer,
                        gold=slot,
                        mirror=opts.index(rival),
                        options=opts,
                        question="\n".join(parts),
                        candidate=[v in seq[-2:] for v in opts],
                    )
                )
    check(len(data) == 768 and len({r["id"] for r in data}) == 768, "bad lists")
    return data


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest([data, [project.fit.factor.render(r) for r in data]])
    }
