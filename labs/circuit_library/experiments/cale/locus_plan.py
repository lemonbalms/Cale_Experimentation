"""246–247. Independent weight, position and layer-31 decomposition tests."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import keypath_plan as old
from experiments.cale import (
    lab_plan,
    preflight,
    readmap,
    recombine_plan,
    region_audit,
    spacing_inputs,
    trio_plan,
)
from experiments.cale.causal_stats import check

ROOT = old.ROOT
COHORTS = {"246": (280472, 280473), "247": (280474, 280476)}
SEEDS = {
    s: f"locus-{g}{c}"
    for g, pair in COHORTS.items()
    for s, c in zip(pair, "ab", strict=True)
}
INPUTS, PAIRS, PREFIXES = old.INPUTS, old.PAIRS, old.PREFIXES
SITES = readmap.SITES
U, OTHER = 55, 62
POSITIONS = {
    "only55": (U, True),
    "only62": (OTHER, True),
    "keep55": (U, False),
    "keep62": (OTHER, False),
}
WEIGHTS = (
    "clean",
    "restore",
    "swap_all",
    "undo_all",
    *(f"{a}.{b}" for a in readmap.EDITS for b in ("all", *POSITIONS)),
)
COMPONENTS = ("full", "key", "interaction")
PATHS = (
    "value",
    "both",
    "undo",
    *(f"{a}{s}" for a in COMPONENTS for s in ("", "+", "-")),
)
MODES = ("pass", "cut")
PREVIOUS = "bb5fd6beeb24ac45d2e277d89a89e8f8a8f702e16086c15c75d10ae4c55ebb74"
FIT = "9a6daeb06fd1a89cabf527729d3658d75182bd7d0eac127149020da293e1a278"
RULES = {
    "sample": "First four eligible panels after 280469. Exclude every earlier sorted number set (11280) and repeats. Two separate 96-list cohorts, four strata of 24, each pair sixteen times. First and second slot with original and relabeled prompts. Original 94 tokens, single-sequence expert grid.",
    "baseline": "Before intervention replay the study 245 report and fit hashes. Freeze all basis, controls, weights, and XOR patch hashes. Verify 224 calibration. Use the original native gate from 228 on both cohorts (16 tests). Freeze all original outputs before intervention, require exact replay, never drop a list.",
    "physical": "At 27/31/35 remove the frozen letter subspace at all positions on independent BF16 matrix copies, or either matched sham. Require exact hidden outputs after restoring matrices and on copying all rows in both directions. Compare original and both controls separately to removal. Require losses above 0.50 joint success and 8 preference units. In original prompts require positive mean accuracy and margin losses for first slot and positive first minus second loss differences. Average relabelings within a list.",
    "retention": "Separate tests against clean for second slot alone. Loss below 0.10 mean accuracy and below 1.0 mean strongest-rival gap. Report both, do not assume no collateral effects from intact choice counts.",
    "position": "At all three layers compute both V projections on each branch's own incoming state. Replace only 55 or all except 55. Compare same intervention at 62, both matched shams, and clean (only) or erased (keep). For specific disruption and rescue require positive joint, swing and first-slot accuracy and margin contrasts. Test whether only55 approximates erasure and keep55 approximates clean using mean absolute paired differences <0.10 joint and <2 swing separately. Compare first-slot accuracy and gap difference to second-slot for only and keep relative to the 62 control.",
    "key": "Use unedited weights. In both directions transfer both K,V at U of 27 and 35, resetting U to receiver immediately. At 31 hold incoming suffix fixed and get o_proj inputs a,k,v,b for neither, key, value, both. Intervene over all 38 later positions with v plus full (b-v), key (k-a), or interaction (b-v)-(k-a). Verify both reconstruction and cancellation through final scores. Compare each to v and two equal-length rotations (+/-90 degrees in adjacent coordinate planes) of its own increment around v. Require positive net unique target choices and strongest-rival gap over all three. Compare key vs interaction separately using both metrics in both directions. A missing effect is inconclusive. No head search.",
    "stats": "Each new claim must pass in both cohorts separately. All four stratum means and both resampling lower bounds strictly above threshold for continuous terms. Exact empirical convolution on integer paired sums for discrete terms. A unit is one list. Family 256 at 0.025/256, including the native gate. Never promote an unplanned subgroup.",
    "sites": SITES,
    "positions": POSITIONS,
    "weights": WEIGHTS,
    "path": PATHS,
    "modes": MODES,
    "seeds": SEEDS,
    "source": PREVIOUS,
    "fit": FIT,
    "budget": trio_plan.FAMILY,
    "draws": trio_plan.DRAWS,
    "random": trio_plan.RANDOM,
    "calibration": trio_plan.RULES["calibration"],
}


def previous():
    r = preflight.read(ROOT / "readmap-report.json")
    check(
        lab_plan.digest(r) == PREVIOUS and r["fit"] == FIT and r == readmap.main(ROOT),
        "pilot changed",
    )
    return r


def history():
    seen = old.history()
    found = []
    check(len(seen) == 11280, "prior lists")
    for s in range(280470, max(SEEDS) + 1):
        try:
            rows = recombine_plan.layout_rows(s)
        except ValueError as e:
            if str(e) not in ("overlap with previous state experiment", "reused lists"):
                raise
            continue
        sets = {tuple(sorted(r["list"])) for r in rows}
        if len(sets) != 48 or seen & sets:
            continue
        region_audit.include(seen, rows)
        found.append(s)
    check(found == list(SEEDS) and len(seen) == 11472, "historical identities")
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
                    f"locus-{seed}-{k}-{j}",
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
    for seq in ids:
        check(all(tok.decode([seq[q]]) == "]" for q in (U, OTHER)), "brackets")
    for k in range(48):
        for i, j, n in PREFIXES:
            x, y = ids[4 * k + i], ids[4 * k + j]
            check(x[:n] == y[:n] and tok.decode([x[55]]) == "]", "shared prefix")
    return ids, contract(seed, rows, info)


if __name__ == "__main__":
    history()
    previous()
    with redirect_stdout(sys.stderr):
        tok = preflight.check_tokenizer(Path(sys.argv[1]))
    print(json.dumps({s: tokens(s, tok)[1] for s in SEEDS}, indent=2))
