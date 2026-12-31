"""Prospective tests of value, gain, control geometry and wording dependence."""

import json
import random
import string
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_chicory as old
from experiments.cale.causal_stats import check

ROOT, caraway, chervil = old.ROOT, old.caraway, old.chervil
CODES, CUE, AXIS, variants = old.CODES, old.CUE, old.AXIS, old.variants
SEED = 778632
CELLS = 48
DRAWS = 10000
FAMILY = 524288
READS = old.READS
A, B = caraway.TEMPLATES
FRAMES = (A, A.replace("state", "print"), B.replace("print", "state"), B)
LABELS = ("list/state", "list/print", "sequence/state", "sequence/print")
ROTATIONS = ("between", "within", "joint")
CROSS = ("verb", "frame", "both")
NAMES = (
    "native",
    "swap",
    *(k + s for k in ROTATIONS for s in ("R", "L")),
    "value",
    "gain",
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
    *CROSS,
)
# Two-sided families, including separate diagnostics with an identical input vector.
TESTS = (
    "total",
    "withinOnly",
    "retained",
    "betweenWithin",
    "betweenJoint",
    "jointWithin",
    "valueGain",
    "valueShare",
    "valueNeed",
    "gainShare",
    "gainNeed",
    "induce",
    "restore",
    "cue",
)
WORD_TESTS = (
    "originalState",
    "originalPrint",
    "originalDiff",
    "listState",
    "listPrint",
    "sequenceState",
    "sequencePrint",
    "frame",
    "verb",
    "interaction",
    "sourceFrame",
    "receiverFrame",
    "sourceVerb",
    "receiverVerb",
    "nativeFrame",
    "nativeVerb",
)
TAILS = 2 * 2 * 2 * (2 * CELLS * len(TESTS) + 6 * len(WORD_TESTS))
PLAN = {
    "study": 632,
    "seed": SEED,
    "previous": lab_plan.digest(old.PLAN),
    "axis": AXIS,
    "templates": FRAMES,
    "conditions": LABELS,
    "names": NAMES,
    "placements": CODES,
    "tests": TESTS,
    "word_tests": WORD_TESTS,
    "tails": TAILS,
    "family": FAMILY,
    "draws": DRAWS,
    "632": "Two fresh blocks of 96 stems, three contexts, two placements, two questions, two frames crossed with two single-token verbs. Repeat the previous layer 35 attention change with fixed 35 MLP. Every layer from 36 onwards is live for the primary readout. Also read only axis 140 at A38 with later writes frozen as in 628. Compare the target minus the same rival as in 628. Check strict top wins and losses for every arm. BF16 governs each decision. Repeat tests on final FP64 two-row diagnostic scores without promoting them.",
    "633": "Reshape the actual rounded Y35 displacement as 4 streams by 2048 features. Rotate by half exchange with one minus sign over streams (between, the old control), within features of each stream (within), and both in sequence (joint). Test both orientations. Match actual rounded lengths. Total decrease beyond all six absolute controls, separately beyond within-only and beyond the original between pair. For specificity compare mean absolute effects over the signs, between minus within, between minus joint, joint minus within. Require the first two positive in every cell for feature orientation dependence of the between control. Compare the fraction of actual displacement energy in the span of the two unscaled source values, aggregated by stem. Measure geometry before viewing outcomes. Require each length ratio 0.95..1.05 and absolute cosine with the native displacement <=0.05 per worker and placement. Also check between versus joint and within versus joint.",
    "634": "Capture the 2048 unscaled projection values and four post-attention gains at 35. Verify native products, BF16 sum order, and reconstruct the donor. Cross values and gains before the product. Test absolute value-only minus absolute gain-only effect. Value share and necessity require a negative effect beyond half the absolute total, for value alone and swap minus gain. Reverse for gain. Require negative total vs within in every cell and the absolute comparison plus both half tests for dominance. Keep the stricter six-control total separate. Record swap-value-gain+native interaction. No persistent edits.",
    "635": "Recompute the induced change of 36 head 22 from the 35 intervention. Test insertion and restoration against zero, adjacent heads 21 and 23 and both within-head rotations, as in 629. Also test natural opposite-question insertion against its rotations. Reuse the original insert with the other verb, frame, or both as the SOURCE of the ADDITIVE 128-coordinate change to the recipient native head, keeping letters and cue fixed. Verify self-transfer exactly. Report donor-to-recipient matrices and translation energy error. Withhold any source or receiver test if relative RMS translation error exceeds 5 percent in any constituent worker and placement or zero donor energy.",
    "636": "Pair all conditions on a stem within block and context. Test original list/state mean negative, sequence/print positive and latter minus former positive, all three required per block for sign replication. Average placements and cues inside each stem. In the crossed design, test each diagonal, B minus A frame, print minus state, and the difference of verb effects B minus A. Frame-specific reversal requires both A diagonals negative and both B diagonals positive plus frame contrast. Verb-specific reversal requires both state negative and both print positive plus verb contrast. Repeat frame and verb contrasts on induced changes averaging over receivers, and on receivers averaging over sources. NativeFrame and NativeVerb use opposite-question insertions. These are conditional transfer tests. A nonsignificant other side cannot establish exclusivity.",
    "637": "Each sign must beat zero on the paired difference after subtracting the largest absolute specified control per stem, or using the specified signed contrast. Exact one-sided sign tail excluding zeros < .025/524288, positive oriented mean and net signs in each 24-stem quarter. Original and opposite queries each >=80 strict hits, >=17 and positive mean margin in every quarter. No dropping cells. Require both independent blocks and every relevant single-B cell. Separate other contexts and each readout. Bootstrap 10000 times resampling whole stems within each block. Check permutations, earlier positions and exact native logit recovery. This study cannot change study 631.",
}


def indices(i):
    check(0 <= i < CELLS, "row")
    return i // 24, i // 8 % 3, i // 2 % 4, i % 2


def position(i):
    return 5 * (i % 2)


@lru_cache(maxsize=1)
def stems():
    _, six, _ = chervil.history()
    for a in range(2):
        for b in range(2):
            six.update(frozenset(x) for pair in chervil.words(a, b) for x in pair)
    for i in range(0, 24, 6):
        six.update(frozenset(x) for pair in caraway.words(i) for x in pair)

    study = old
    for _ in range(10):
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
            words(i), stems()[96 * (i // 24) : 96 * (i // 24 + 1)], strict=True
        )
    ]


def encode(tok, job):
    task = caraway.prompts.prev.prev.prev.p.task.encode
    out = []
    for i in range(CELLS):
        cue, token = CUE[position(i)]
        template = ((FRAMES[i // 2 % 4], (cue, "last")),)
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
    for i in range(0, CELLS, 8):
        for cue in (0, 1):
            for k in (0, 4):
                a, b = (out[i + cue + k + j][0] for j in (0, 2))
                changes = [
                    n for n, (u, v) in enumerate(zip(a, b, strict=True)) if u != v
                ]
                check(len(changes) == 1 and changes[0] < 23, "single verb token")
    return out


@lru_cache(maxsize=1)
def spec():
    v = old.spec()
    check(
        v == json.loads((ROOT / "pivot-chicory-inputs.json").read_bytes())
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
