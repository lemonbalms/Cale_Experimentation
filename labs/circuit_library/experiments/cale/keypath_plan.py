"""242–243. Conditional comparisons and key contributions on unseen lists."""

import json
import sys
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path

from experiments.cale import keypath_replay as replay
from experiments.cale import (
    lab_plan,
    preflight,
    recombine_plan,
    region_audit,
    spacing_inputs,
    trio_plan,
)
from experiments.cale import trio_context as grid
from experiments.cale.causal_stats import check

ROOT = trio_plan.ROOT
COHORTS = {"242": (280463, 280464), "243": (280468, 280469)}
SEEDS = {
    s: f"keypath-{g}{c}"
    for g, pair in COHORTS.items()
    for s, c in zip(pair, "ab", strict=True)
}
INPUTS, PAIRS, PREFIXES = trio_plan.INPUTS, trio_plan.PAIRS, trio_plan.PREFIXES
SITES = trio_plan.TARGET
MODES = trio_plan.MODES
CONTROLS = "ACW"
TAGS = tuple("".join(x) for x in product("vb", repeat=3))


def substitute(code, site, symbol):
    i = SITES.index(site)
    return code[:i] + symbol + code[i + 1 :]


def paths():
    d = grid.READS.copy()
    for tag in TAGS:
        d[tag] = tag
    for c in CONTROLS:
        d[c * 3] = c * 3
        for i in SITES:
            t = substitute("bbb", i, c)
            d[t] = t
    return d


READS = paths()
SECOND = {k: trio_plan.SECOND[k] for k in ("l", "u1", "pass.triple", "cut.triple")}
ANCHORS = {k: READS[k] for k in ("000", "bbb", "vvv", "undo")}
ARMS = (
    *INPUTS,
    *grid.PATHS,
    *trio_plan.old.UNDO,
    *(m + ".read." + k for m in MODES for k in READS),
    *("second." + k for k in (*SECOND, *trio_plan.old.UNDO)),
    *("second." + m + ".read." + k for m in MODES for k in ANCHORS),
)

RULES = {
    "prior": lab_plan.digest(replay.RULES),
    "replay": "No fresh inference before 241 exactly reconstructs all four scores in the 192 x 78 previous grid. Preserve all failed gates in 237/238. No head or destination scan.",
    "sample": "Take the first four valid 48-list panels from 280463 after excluding all 11088 sorted sets and overlaps within the fresh set. Two cohorts of 96, four strata of 24, each ascending pair 16 times per cohort. Use all lists, 94 tokens, four native prompt versions per list, single-sequence fixed expert grid and frozen study 224 directions. Second slot is a descriptive control.",
    "gate": "Require the unchanged native gate from 228 in both cohorts, all native scores and prefix masks to replay, all undo trajectories identical and K+V identical to U replacement in the suffix. Require 96 matching diagnostics per site and direction for any key specificity claim.",
    "joint": "Count simultaneous L old, R new, just 27/31/35 new and all except them old. Require the strict rate to exceed 0.6. Keep this distinct from the original failed single-setting contrast.",
    "routes": "Take high minus low at each of 25/30/35/39 on new-letter unique win and margin for each absolute state of (27,31). Average all four inside each list. Require 35 positive and above each alternative, separately for both backgrounds. Test the 35 gain at 00 minus 11 separately, with no conditioning on wins. Report gains/losses, starting margin bins, available wins and each context's full scores.",
    "partial": "At 35 alone perform the factorial K,V edit in each earlier pair state. Average the four states within a list. Test K alone, V alone, K after V and V after K against zero, separately by direction on target letter (pass new, cut old). Describe the interaction and its reversal. Do not pool directional evidence.",
    "keys": "With V donors at 27/31/35, apply all eight key subsets. Compare all K vs none and three matched controls. For each site test adding its key last vs leaving it out and vs matched controls applied only there. Also test its Shapley increment averaged over all six orders. Require both metrics and all controls for specificity, independently per direction. Require positive Shapley increment in both metrics separately for average contribution. Describe first, last, loss, rescue and ties with all lists retained.",
    "controls": "Rotate only raw K displacement by floor(d/3),floor(d/5), or use a norm-matched incorrect endpoint at each selected site. In every case transfer the identical true V. Check post-cast norm ratio within 2 percent, rotation absolute cosine below 0.95. Hold U on recipient trajectory after each layer. Recompute controls in both directions.",
    "local": "Descriptive geometry only. On unchanged incoming receiver suffix at each site, vary only U raw K and V. Measure downstream o_proj inputs on all 38 suffix positions together. Record norms of K and V effects on both backgrounds, their interaction and the cosine between the two V effects. No per-head or per-position selection. Do not equate these norms to attention probabilities or downstream causal contributions.",
    "statistics": "One binary unique target win vs all other outcomes, target logit minus strongest competing logit. Analyze pass and cut separately. Apply the 237 procedure with 0.025/256 one-sided lower tails, four stratum means and both seeds for margins, strict thresholds. Integer convolution for sums over four contexts and six orders before division. Require each cohort separately. Do not use the descriptive diagnostics to override failed tests.",
    "budget": trio_plan.FAMILY,
    "draws": trio_plan.DRAWS,
    "seeds": trio_plan.RANDOM,
    "inputs": SEEDS,
    "calibration": trio_plan.RULES["calibration"],
    "grid": lab_plan.digest(grid.RULES),
    "arms": ARMS,
    "read": READS,
    "second": SECOND,
    "anchor": ANCHORS,
}


def history():
    seen = trio_plan.history()
    found = []
    for s in range(280463, max(SEEDS) + 1):
        try:
            rows = recombine_plan.layout_rows(s)
        except ValueError as e:
            if "overlap with previous state experiment" not in str(e):
                raise
            continue
        sets = {tuple(sorted(r["list"])) for r in rows}
        if len(sets) != 48 or seen & sets:
            continue
        region_audit.include(seen, rows)
        found.append(s)
    check(found == list(SEEDS) and len(seen) == 11280, "historical identities")
    return seen


def generate(seed):
    check(seed in SEEDS, "panel")
    source = recombine_plan.layout_rows(seed)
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
                    f"keypath-{seed}-{k}-{j}",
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


if __name__ == "__main__":
    history()
    with redirect_stdout(sys.stderr):
        tok = preflight.check_tokenizer(Path(sys.argv[1]))
    print(json.dumps({s: tokens(s, tok)[1] for s in SEEDS}, indent=2))
