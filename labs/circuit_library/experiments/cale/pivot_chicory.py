"""Pre-register the layer 35 to 36 causal bridge and competing carry route."""

import json
import random
import string
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_cacao as old
from experiments.cale import pivot_caraway as caraway
from experiments.cale import pivot_chervil as chervil
from experiments.cale.causal_stats import check

ROOT = old.ROOT
SEED = 778628

CUE, CODES, AXIS, ARMS = old.CUE, old.CODES, old.AXIS, old.ARMS
position, variants = old.position, old.variants


FAMILY = 524288
HEADS = (21, 22, 23)
DRAWS = 10000
CELLS = 24
INPUTS = ("native", "swap", "right", "left")
PAIR = {
    "total": ("swap", "native"),
    "carry": ("carry", "native"),
    "carryNeed": ("swap", "relay"),
    "relay": ("relay", "native"),
    "relayNeed": ("swap", "carry"),
    "induce": ("put22", "native"),
    "restore": ("swap", "hold22"),
    "cue": ("cue", "native"),
}
TESTS = {
    "total": ("right", "left"),
    "carry": ("carryR", "carryL"),
    "carryNeed": ("right", "left"),
    "relay": ("relayR", "relayL"),
    "relayNeed": ("right", "left"),
    "induce": ("put21", "put23", "putR", "putL"),
    "restore": ("hold21", "hold23", "holdR", "holdL"),
    "cue": ("cueR", "cueL"),
}
NAMES = (
    "native",
    "swap",
    "right",
    "left",
    "carry",
    "carryR",
    "carryL",
    "relay",
    "relayR",
    "relayL",
    "put21",
    "put22",
    "put23",
    "putR",
    "putL",
    "hold21",
    "hold22",
    "hold23",
    "holdR",
    "holdL",
    "cue",
    "cueR",
    "cueL",
)
READS = ("axis", "live")
TAILS = CELLS * 2 * len(READS) * 2 * 2 * sum(1 + len(ctrl) for ctrl in TESTS.values())
PLAN = {
    "study": 628,
    "seed": SEED,
    "previous": lab_plan.digest(old.PLAN),
    "axis": AXIS,
    "heads": HEADS,
    "family": FAMILY,
    "tails": TAILS,
    "templates": caraway.TEMPLATES,
    "placements": CODES,
    "draws": DRAWS,
    "pairs": PAIR,
    "controls": TESTS,
    "names": NAMES,
    "reads": READS,
    "628": "Two untouched blocks of 96 stems, two wordings, first/last questions, BX/XB, BB/XX and XY/YX. Change only the last-token attention35 write, using the opposite question on the same letters. Keep the original layer 35 MLP write. Restore and check native BF16 order. Recompute layer 36. Swap means both edited Y35 and its induced attention36 and MLP36 writes. Carry means only the edited Y35. Relay means only those two induced writes. Test put and removal of each route in the 2x2 factorial. Repeat for two size-matched orthogonal rotations of the actual Y35 change. Primary target-minus-other-end gap, BB against X, XX against B. Track strict top hits, ties, losses and gains in every arm.",
    "629": "Swap the induced head 22 input to the layer 36 output projection (128 coordinates) into the native run and separately restore only those coordinates in the edited run. Recompute the layer 36 MLP each time. Compare to heads 21 and 23 and two equal-length rotations within the same head from each endpoint. Positive control: independently insert the opposite-question head 22 in the native run with its own rotations. Measure alignment of induced vs opposite head moves, energy ratio and tensor equality counts. Restore the intervened head in both directions and verify exact Y36 endpoints.",
    "630": "Use two distinct readouts. Axis: apply frozen recipient writes of layer 37 and attention38 to each Y36. Keep only its difference on axis 140 at A38. Freeze the last three writes before the native mixer. Live: recompute all of layers 37 through 39 for each Y36. Always check unchanged earlier positions and original logits after recovery. Score native vocabulary plus FP64 diagnostic endpoint inner products from identical final vectors. Do not promote an FP64-only result. No changes to persistent parameters.",
    "631": "Test both signs against zero and each absolute control in all 16 cells of each context, with no exclusions. For carryNeed use right minus relayR and left minus relayL. For relayNeed use right minus carryR and left minus carryL. For restore use swap minus the corresponding restored state. BF16 decisions require both original queries >=80/96 strict and each quarter >=17/24 with positive mean margin. Rotation length after rounding 0.95 to 1.05 and |cos| <=0.05 per worker and placement. Require signed means positive after subtracting each absolute control, positive net signs in every quarter, exact one-sided paired sign p < .025/524288 excluding ties. Prespecified negative bridge requires total, induce, restore and cue passing negative in every single-B cell, with restoration reducing the size of the treatment mean in each cell. Carry or relay dominance requires both put and need negative beyond controls, at least half of each negative total in every cell and passing total. Report each read separately and require both for joint claims. Describe interaction swap-carry-relay+native, per-stem sign and alignment, paired 95% intervals by resampling whole stems 10000 times within each block. Do not declare independent mechanisms from a failed bridge.",
}


def indices(i):
    check(0 <= i < CELLS, "row")
    return i // 12, i // 4 % 3, i // 2 % 2, i % 2


@lru_cache(maxsize=1)
def stems():
    _, six, _ = chervil.history()
    for a in range(2):
        for b in range(2):
            six.update(frozenset(x) for pair in chervil.words(a, b) for x in pair)
    for i in range(0, 24, 6):
        six.update(frozenset(x) for pair in caraway.words(i) for x in pair)

    study = old
    for _ in range(9):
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


def rival(i):
    _, k, _, cue = indices(i)
    return [
        [
            (w[5 * (1 - cue)] if k != 1 else (x[4] if z == 0 else "B"))
            for z, w in enumerate(row)
        ]
        for row, x in zip(
            words(i), stems()[96 * (i // 12) : 96 * (i // 12 + 1)], strict=True
        )
    ]


def encode(tok, job):
    task = caraway.prompts.prev.prev.prev.p.task.encode
    out = []
    for i in range(CELLS):
        cue, token = CUE[position(i)]
        template = ((caraway.TEMPLATES[i // 2 % 2], (cue, "last")),)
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
        v == json.loads((ROOT / "pivot-cacao-inputs.json").read_bytes())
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
