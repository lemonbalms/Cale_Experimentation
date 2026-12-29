"""228-229. Which part of the first bracket persists, and which moves it forward?"""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import atlas_plan as previous
from experiments.cale import lab_plan, preflight, region_audit, spacing_inputs
from experiments.cale.causal_stats import check

ROOT = Path(__file__).parent
PROBE = "1680ba0e1179c3d79a2cf4c0df0e36f6cee7922838a38bbac5c6a01c05ab7614"
COHORTS = {"228": (280439, 280440), "229": (280442, 280444)}
SEEDS = {
    s: f"limb-{g}{x}"
    for g, ss in COHORTS.items()
    for s, x in zip(ss, "ab", strict=True)
}
PAIRS = previous.PAIRS
PREFIXES = ((0, 1, 54), (2, 3, 54), (0, 2, 57), (1, 3, 57))
INPUTS = ("0", "1", "2", "3")
TAGS = "rageh"
CUTS = (0, 1, 2, 4, 8, 16, 15, 23, 27, 29, 30, 31)
MODES = ("pass", "cut")
ARMS = (
    *INPUTS,
    "l",
    "plus",
    "alone",
    "second.l",
    "second.plus",
    "second.alone",
    "wrong",
    "minus",
    *(f"u{m}" for m in range(32)),
    *(f"t{m}" for m in CUTS),
    *(f"{k}.{v}" for k in MODES for v in ("v", "w", "rot0", "rot1", "undo")),
    "pass.wrong",
    "late.on",
    "late.off",
    "late.reset",
    "late.rescue",
)
RULES = {
    "reference": PROBE,
    "inputs": lab_plan.digest(previous.inputs()),
    "design": "First four 48-list seeds after 280434 excluding 10512 previous sorted sets and one another. Two cohorts of 96, same ascending six labels, first and second number slots, same 94-token fixed grid. Reuse only six direct 224 differences. No selection on outcomes.",
    "gate": "Before edits each original needs >=72/96 unique correct, >=64/96 simultaneous correct in each prefix pair, positive signed wins and margins. All shared prefixes throughout all 40 layers and all baseline replays must agree. Reconstruct both first-slot native F24 endpoints exactly and replay four scores on old 225a in 227 before scoring new lists.",
    "site": "First-slot L must select old. L+U must select new and beat L, U alone, minus and wrong (224 norm-matched same start) for new. Require positive interaction in new minus old score, (L+U minus L) minus (U minus original). Cross L and U for each slot. Second-slot and per-pair effects descriptive.",
    "factors": "Five realized operands (R+A*G)+E*H. Bits 1,2,4,8,16 denote changed input residual, raw attention, its injection weights, raw expert block, its injection weights. Use all 32 codes at U on L output (u). On L+U output (t) vary each operand from each end. Input mixing is upstream and folded into raw outputs. U before=55, later=56:94.",
    "residual": "Primary R pass u1 needs new and must beat u0, other four single terms, t0 (suffix only), pass wrong, two rotations and V/W displaced changes for new. R cut t30 needs old and must beat t31, four other single cuts, u31 (U only), rotations and V/W for old. Require positive R differences on new choice and margin for all 16 paired u backgrounds and all tested paired t backgrounds. For both pass and cut restore state and four scores. Report all five effects in isolation on each background and individual joint successes. A failed control disallows the full claim.",
    "late": "At 24 change only raw linear attention outputs after U on each input. Recompute the downstream expert block. Require exact equivalence on all 94 positions and four scores to t0 on L and u31 on L+U. Reverse the swap and require exact endpoint recovery. Require changed raw attention, equal residual and attention injection weights after U, no changes before U. This certifies a path into the suffix, not decision necessity. Separately require t0 retains old, u31 selects new, t31 beats t0 for new and u0 beats u31 for old to claim selectivity at U.",
    "controls": "Each rotated R edit norm error <=1e-9, absolute cosine <0.95, nonzero intended length. Move the realized output step to V or W, require norm within 2% and cosine >0.99. Wrong step norm within 2% for input and R pass. Retain controls that miss and fail that gate.",
    "statistics": "Signed unique win (+1 else -1), margin versus strongest rival except interaction. Each required contrast passes four positive 24-list means and 0.025/2048 lower quantile over 100000 paired within-stratum samples via spacing_data.tests. Require both cohorts separately. Report failed and exploratory results. No inference from a nonsignificant contrast to equivalence.",
    "arms": ARMS,
    "prefixes": PREFIXES,
}


def history():
    seen = previous.history()
    for s in SEEDS:
        region_audit.include(
            seen, previous.prev.old.prior.prev.first.old.prior.layout_rows(s)
        )
    check(len(seen) == 10704, "history")
    return seen


def generate(seed):
    check(seed in SEEDS, "panel")
    source = previous.prev.old.prior.prev.first.old.prior.layout_rows(seed)
    rows = []
    for k in range(48):
        first = PAIRS[k % 6]
        other = "".join(x for x in "ABCD" if x not in first)
        order = first + (other[::-1] if (k // 6) % 2 else other)
        for j in range(4):
            rows.append(
                spacing_inputs.frame(
                    source,
                    k,
                    k,
                    (k // 12) % 2,
                    j // 2,
                    order,
                    j % 2,
                    -1,
                    f"limb-{seed}-{k}-{j}",
                )
            )
    return rows


def contract(seed, rows, info):
    return {
        "seed": seed,
        "rows": lab_plan.digest(rows),
        "input": info,
        "rules": lab_plan.digest(RULES),
    }


def tokens(seed, tok):
    rows = generate(seed)
    ids, info = spacing_inputs.encode(rows, tok)
    for k in range(48):
        for i, j, n in PREFIXES:
            x, y = ids[4 * k + i], ids[4 * k + j]
            check(x[:n] == y[:n] and tok.decode([x[55]]) == "]", "shared prefix")
    return ids, contract(seed, rows, info)


def inputs():
    data = preflight.read(ROOT / "limb-inputs.json")
    check(
        lab_plan.digest(data)
        == "a495472c990b9e70a811608bfe2b682110c9be67f80cf30362c7fa7d110f0223",
        "signature",
    )
    return data


if __name__ == "__main__":
    history()
    with redirect_stdout(sys.stderr):
        tok = preflight.check_tokenizer(Path(sys.argv[1]))
    print(json.dumps({s: tokens(s, tok)[1] for s in SEEDS}, indent=2))
