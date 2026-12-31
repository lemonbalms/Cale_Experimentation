"""Locate early residual writers and test one preselected writer on new stems."""

import json
import random
import string
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_caraway as caraway
from experiments.cale import pivot_chervil as chervil
from experiments.cale import pivot_ledger as ledger
from experiments.cale import pivot_rooibos as old
from experiments.cale.causal_stats import check

ROOT = old.ROOT
SEED = 778625

CUE, CODES, AXIS, ARMS = old.CUE, old.CODES, old.AXIS, old.ARMS
position, variants = old.position, old.variants
WRITES = ledger.WRITES[:73]
PANELS = ((1, 2), (3, 4))
FAMILY = 65536
TAILS = 3 * 2 * 2 * 2 * 2 * 3 * 5
PLAN = {
    "study": 625,
    "seed": SEED,
    "previous": lab_plan.digest(old.PLAN),
    "codes": CODES,
    "panels": PANELS,
    "axis": AXIS,
    "arms": ARMS,
    "writes": WRITES,
    "template": caraway.TEMPLATES[0],
    "family": FAMILY,
    "tails": TAILS,
    "625": "One wording (state), first vs last cue, four new disjoint blocks of 96 stems. Exact BF16 last position replay for all 73 writes through layer 35. Compare one donor write, all but one donor write, and an expanding donor prefix. Freeze every later write including attention38. Project the difference at A38 onto the old 140 axis in FP64. Let x be projected full Y35 swap, d be projected single change or full minus omission. Compute sum(x*d)/sum(x*x) in each cell. Rank by minimum over two blocks (1 and 2 only), two cues, two single-B placements and both contrasts. Tie by earlier index. Keep one winner even if weak. Report prefix fractions and first crossing of half. Do not infer unique attribution or free downstream response.",
    "626": "Freeze the winner before reading scores. Blocks 3 and 4 alone test transfer of the same sign in all 8 single-B cells for both alignments, and a negative host target-minus-rival logit gap shift for both put and drop (full minus omission), through direct A38, final streams 14 only, and 14 restored contrast. Require original and opposite cue >=80/96 strict and >=17/24 per quarter with positive mean margin per quarter, all contrasts against zero and absolute controls (two rotations and two prior peer axes, BF16 length ratio 0.95..1.05 per worker-placement for each endpoint, |cos|<=.05 for rotations), positive net signs each quarter, positive oriented means and exact one-sided sign p<.025/65536, ties excluded. Per-cell majority requires both alignment and direct gap effect at least half of full in all held-out cells with negative full shifts. Report BB/XX and XY/YX separately with the same gates. Reconstruct both endpoints and original logits, record all strict losses, ties and gains. All decisions use new lists only. No retuning or general intelligence claim.",
}


def indices(i):
    check(0 <= i < 24, "row")
    return i // 6, i // 2 % 3, 0, i % 2


@lru_cache(maxsize=1)
def stems():
    _, six, _ = chervil.history()
    for a in range(2):
        for b in range(2):
            six.update(frozenset(x) for pair in chervil.words(a, b) for x in pair)
    for i in range(0, 24, 6):
        six.update(frozenset(x) for pair in caraway.words(i) for x in pair)

    study = old
    for _ in range(7):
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
            if len(out) == 384:
                return out
    raise RuntimeError("not enough disjoint sets")


def words(i):
    panel, c, _, _ = indices(i)
    return [variants(w)[c] for w in stems()[96 * panel : 96 * (panel + 1)]]


def rival(i):
    _, k, _, cue = indices(i)
    return [
        [
            (w[5 * (1 - cue)] if k != 1 else (x[4] if z == 0 else "B"))
            for z, w in enumerate(row)
        ]
        for row, x in zip(
            words(i), stems()[96 * (i // 6) : 96 * (i // 6 + 1)], strict=True
        )
    ]


def encode(tok, job):
    task = caraway.prompts.prev.prev.prev.p.task.encode
    out = []
    for i in range(24):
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
        v == json.loads((ROOT / "pivot-rooibos-inputs.json").read_bytes())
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
