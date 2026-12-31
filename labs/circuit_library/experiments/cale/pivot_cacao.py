"""Separate last-dot-product rounding from the head-22 transfer test."""

import json
import random
import string
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_caraway as caraway
from experiments.cale import pivot_chervil as chervil
from experiments.cale import pivot_senna as old
from experiments.cale.causal_stats import check

ROOT = old.ROOT
SEED = 778627

CUE, CODES, AXIS, ARMS = old.CUE, old.CODES, old.AXIS, old.ARMS
position, variants = old.position, old.variants

FAMILY = 524288
TAILS = 2 * 2 * 2 * 3 * 2 * 5
PLAN = {
    "study": 627,
    "seed": SEED,
    "previous": lab_plan.digest(old.PLAN),
    "axis": AXIS,
    "arms": ARMS,
    "family": FAMILY,
    "tails": TAILS,
    "template": caraway.TEMPLATES[0],
    "head": 22,
    "placements": CODES[0],
    "design": "Two untouched blocks of 96 single-B stems, state wording. Same last-token head22 put and final stream 1+4 test as 622. Retain BX and XB and both queries. Primary replication is XB last through streams 1+4 only, separately in each block against the original .025/524288 threshold. Keep native BF16 logits for the decision. Compare to the identical final mixer vectors scored on target and rival only by FP64 summation of FP64 products of the original rounded arguments. Check complete native logits, controls, restoration and eligibility. Also report direct and restore-14 effects. No new verdict on 622 or held-out transfer if only unrounded scores pass.",
    "precision": "For each contrast, require eligible native questions in both directions and the same length, rotation and paired sign gates as 626 with .025/524288 and 4 quarters. Describe changes of sign and tie counts against each control. A precision sensitivity requires different primary decisions for that pair of scoring methods in both new blocks. Do not treat one as an accuracy improvement or the cause of a historical failure.",
}


def indices(i):
    check(0 <= i < 4, "row")
    return i // 2, 0, 0, i % 2


@lru_cache(maxsize=1)
def stems():
    _, six, _ = chervil.history()
    for a in range(2):
        for b in range(2):
            six.update(frozenset(x) for pair in chervil.words(a, b) for x in pair)
    for i in range(0, 24, 6):
        six.update(frozenset(x) for pair in caraway.words(i) for x in pair)

    study = old
    for _ in range(8):
        six.update(
            frozenset(x) for w in study.stems() for pair in variants(w) for x in pair
        )
        study = study.old
    six.update(frozenset(x) for panel in study.stems() for pair in panel for x in pair)
    seen = {frozenset(c.upper() for c in word) for word in six}
    rng = random.Random(SEED)
    out = []
    for _ in range(200000):
        w = "".join(rng.sample(string.ascii_uppercase[4:], 6))
        fresh = {frozenset(x) for pair in variants(w) for x in pair}
        if len(fresh) == 4 and seen.isdisjoint(fresh):
            out.append(w)
            seen.update(fresh)
            if len(out) == 192:
                return out
    raise RuntimeError("not enough disjoint sets")


def words(i):
    panel, c, _, _ = indices(i)
    return [variants(w)[c] for w in stems()[96 * panel : 96 * (panel + 1)]]


def encode(tok, job):
    task = caraway.prompts.prev.prev.prev.p.task.encode
    out = []
    for i in range(4):
        cue, token = CUE[position(i)]
        template = ((caraway.TEMPLATES[0], (cue, "last")),)
        ref = task(tok, "ABCDEF", template)[0]
        check(len(ref) == 64 and ref[23] == token, "cue")
        rows = []
        for pair in words(i)[job::3]:
            for w in pair:
                seq = task(tok, w, template)[0]
                expected = ref.copy()
                expected[40:56:3] = [ord(c) - 33 for c in w]
                check(seq == expected, "token alignment")
                rows.append(seq)
        check(len(rows) == 64, "coverage")
        out.append(rows)
    return out


@lru_cache(maxsize=1)
def spec():
    v = old.spec()
    check(
        v == json.loads((ROOT / "pivot-senna-inputs.json").read_bytes())
        and TAILS <= FAMILY,
        "prior design",
    )
    return {
        "index": v["index"],
        "previous": lab_plan.digest(v),
        "plan": lab_plan.digest(PLAN),
        "block": 0,
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
