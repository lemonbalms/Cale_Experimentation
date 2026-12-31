"""Separate discovery of a post-gate feature group from causal checks of its weights."""

import json
import random
import string
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_crossflow as old
from experiments.cale.causal_stats import check

ROOT, caraway, chervil = old.ROOT, old.caraway, old.chervil
CODES, CUE, AXIS, variants = old.CODES, old.CUE, old.AXIS, old.variants
FRAMES, LABELS = old.FRAMES, old.LABELS
SEED = 778638
HOLDOUT = 48
CELLS = 52
DRAWS = 10000
FAMILY = 524288
SIZES = (1, 4)
ACTIONS = ("put", "omit", "block")
ROT = ("R", "L", "B", "C")
BASES = {"put": "native", "omit": "whole", "block": "native"}
TESTS = ("null", "peer", "active", "half")
NAMES = (
    "native",
    "whole",
    *(
        f"{size}{act}{suffix}"
        for size in SIZES
        for act in ACTIONS
        for suffix in ("", "Peer", *ROT)
    ),
)
READS = ("live", "fixed")
TAILS = HOLDOUT * 2 * len(READS) * len(SIZES) * len(ACTIONS) * len(TESTS) * 2
PLAN = {
    "study": 638,
    "seed": SEED,
    "previous": lab_plan.digest(old.PLAN),
    "templates": FRAMES,
    "placements": CODES,
    "widths": SIZES,
    "reads": READS,
    "names": NAMES,
    "tails": TAILS,
    "family": FAMILY,
    "draws": DRAWS,
    "bases": BASES,
    "tests": TESTS,
    "638": "Use 288 unseen stems. Reserve the last 96 only for ranking, BX/XB with list/state and sequence/print, both queries. Before native ranks or logits, use the actual layer 35 full-attention o_proj input after sigmoid gating. Split 4096 columns into 16 contiguous sets of 256. For each head compute W_h times opposite minus native input in FP64. Score by the sum of dot products with the complete change divided by the total squared norm of the complete change, separately in four wording by placement panels. Both directions are sign reversals, count once. Rank by the worst panel descending, ties by index. Select the first and first four. Fixed competitors are second and ranks 5 through 8. Seal the ranking before replay. Retain original BF16 weights.",
    "639": "Independent first 192 stems, two blocks of 96, four wordings, two questions, two placements in each of three contexts. Hold each recipient's four gains fixed. Swap the entire o_proj input, insert only selected heads (put), return selected heads to native in the complete swap (omit), or zero the corresponding weight columns (block) at the final position only. Verify the selected swap cannot pass through the masked projection, zero-input equivalence, exact output recovery from a separately saved and reloaded column pack, and unchanged parameters. Repeat with the disjoint competitors. Record pack digests and head IDs without releasing weights.",
    "640": "At the layer 35 MLP input match the actual rounded change for each put, omit and block with both signs of a within-stream orthogonal rotation (R,L), and separately the old between-stream active control (B,C). Require length ratio .95 to 1.05 and absolute cosine <=.05 by worker and placement. Recompute the native layer 35 MLP and all of layers 36 through 39 in the primary live run. Separately use the frozen native 35 MLP write and live 36-39 for the fixed run. Verify native permutation, preserved earlier positions and exact logit recovery. Report strict top ranks, lost, gained, ties and target minus rival gap. Record FP64 selected row diagnostic means only.",
    "641": "For put and block use treated minus native gap. For omit use whole minus omitted gap. Negative is predicted. Test each sign beyond four prespecified thresholds in every cell. Null = max absolute matched within rotations. Peer = max of null and absolute competitor. Active = max of peer and two absolute between rotations. Half = max of peer and half the absolute whole change. No positive finding from marginal tests. Require negative peer for both put and omit for transfer, also negative block peer for weight dependence. Further label majority only if put and omit both pass half and the whole mean is negative. Report active controls separately. Exact one-sided sign tail excluding ties below .025/524288, net oriented signs positive in every quarter of 24 and overall positive oriented mean. Both questions need >=80/96 sole wins with each quarter >=17/24 and positive mean margin. Neither high accuracy nor ablation alone establishes a mechanism.",
    "642": "The primary scope is all 16 original BX/XB cells with list/state and sequence/print on both blocks, live only. Report mixed wordings separately and all 32 per context without exclusions. Never promote a partial scope, fixed-only effect or finding in XY/YX or BB/XX to the primary claim. Compare aggregate geometry of held-out contributions against discovery without re-ranking. Bootstrap paired stems 10000 times within block. For the weak sequence/state BX-first originals report errors by strict ties, rival winners, other list letters and off-list. Descriptive checks only. Do not change earlier results.",
}


def indices(i):
    check(0 <= i < CELLS, "row")
    if i >= HOLDOUT:
        return 2, 0, 3 * ((i - HOLDOUT) // 2), i % 2
    return old.indices(i)


position = old.position


@lru_cache(maxsize=1)
def stems():
    _, six, _ = chervil.history()
    for a in range(2):
        for b in range(2):
            six.update(frozenset(x) for pair in chervil.words(a, b) for x in pair)
    for i in range(0, 24, 6):
        six.update(frozenset(x) for pair in caraway.words(i) for x in pair)

    study = old
    for _ in range(11):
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
            if len(out) == 288:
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
        template = ((FRAMES[indices(i)[2]], (cue, "last")),)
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
    for i in range(0, HOLDOUT, 8):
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
        v == json.loads((ROOT / "pivot-crossflow-inputs.json").read_bytes())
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
