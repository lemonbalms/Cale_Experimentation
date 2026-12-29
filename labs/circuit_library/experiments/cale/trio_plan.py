"""237 and 238. Independent three-site and projected-value replications."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import duet_plan as old
from experiments.cale import (
    lab_plan,
    preflight,
    recombine_plan,
    region_audit,
    spacing_inputs,
)
from experiments.cale.causal_stats import check

ROOT = old.ROOT
PROBE = "1a1492ca73a4af2136520efeffd516bcebc2ef30414098c8fc94b2f44c56bd26"
COHORTS = {"237": (280457, 280458), "238": (280460, 280462)}
SEEDS = {
    s: f"trio-{g}{x}"
    for g, seeds in COHORTS.items()
    for s, x in zip(seeds, "ab", strict=True)
}
PAIRS = old.PAIRS
INPUTS = old.INPUTS
PREFIXES = old.PREFIXES
TARGET = (27, 31, 35)
INDEXED = (*TARGET, 39)
CUBE = {
    "27": (27,),
    "31": (31,),
    "35": (35,),
    "pair": (27, 31),
    "left": (27, 35),
    "right": (31, 35),
    "triple": TARGET,
}
OTHER = {
    "alt25": (27, 31, 25),
    "alt30": (27, 31, 30),
    "early": (26, 30, 34),
    "late": (28, 32, 36),
    "alt39": (27, 31, 39),
}
ROTATIONS = ("wrong", "rot0", "rot1")
MODES = ("pass", "cut")


def schedules(primary):
    paths = old.BASE.copy()
    for mode, on, off, letters in (("pass", "1", "0", "wab"), ("cut", "0", "1", "WAB")):
        for key, sites in (CUBE | (OTHER if primary else {})).items():
            paths[mode + "." + key] = old.route.select(sites, on, off)
        if primary:
            for key, char in zip(ROTATIONS, letters, strict=True):
                paths[mode + "." + key] = old.route.select(TARGET, char, off)
    return paths


PRIMARY = schedules(True)
SECOND = schedules(False)
# At indexed layers 27,31,35,39. 0 keeps receiver, b projects both.
CORE = {
    "none": "0000",
    "undo": "uuuu",
    "b": "bb00",
    "k": "kk00",
    "v": "vv00",
    "bbb": "bbb0",
    "kkk": "kkk0",
    "vvv": "vvv0",
    "bbv": "bbv0",
    "bbk": "bbk0",
}
PROJECTIONS = CORE | {
    "vlate": "00vv",
    "klate": "00kk",
    "vrot0": "aa00",
    "vrot1": "cc00",
    "vwrong": "ww00",
    "krot0": "AA00",
    "krot1": "CC00",
    "kwrong": "WW00",
}


def projection_keys(paths):
    return tuple(f"{m}.proj.{key}" for m in MODES for key in paths)


ARMS = (
    *INPUTS,
    *PRIMARY,
    *old.UNDO,
    *projection_keys(PROJECTIONS),
    *("second." + k for k in (*SECOND, *old.UNDO, *projection_keys(CORE))),
)
FAMILY = 256
DRAWS = 1200000
RANDOM = (291973, 291979)
RULES = {
    "replay": PROBE,
    "sample": "First four valid 48-list seeds from 280456. Reject generator overlap and collisions of unordered sets with the 10896 historical lists or within this study. Two separate cohorts of 96. Fixed 224 vectors, six ascending letter pairs equally represented, one Korean prompt at a time, 94 tokens, fixed expert grid. Keep every list. Second slot descriptive only.",
    "native": "Use 228 native gate unchanged, all four scores and prefixes must replay. At least 72/96 correct per prompt type, 64/96 jointly per prefix pair, every shared prefix exactly preserved. Stop if either cohort fails.",
    "source": "At layer 23 output exchange first two labels, vary only U incoming residual at layer 24 with the frozen letter step. Clamp U before 25..39 and preserve downstream state. Pass opens selected layers, cut closes them. Both backgrounds have all 8 settings.",
    "sites": "Both cohorts separately. L must favor old and R new. Triple must win absolutely in each direction, improve over receiver and exceed early, late, alt25, alt30, alt39, both rotations and wrong letter. Require choice and margin. Strict simultaneous success (L old, R new, pass.triple new, cut.triple old) exceeds 60% of all lists. 35 contribution when 27 and 31 closed must improve new choice and margin vs all closed and vs cut.triple on remaining-open background. Compare cut.triple to alt25/30 for old. No uniqueness claim.",
    "control": "Use 235 matched state schedules, 2 circular feature shifts and incorrect endpoint from 224. State rotations before quantization relative norm error <=1e-9 and |cos|<0.95. Wrong state relative norm error <=2% after casting. At raw K,V separately use two circular shifts of the change by floor(d/3) and floor(d/5), and rescale change to wrong endpoint per receiver. Require post-cast relative norm error <=2% and rotation |cos|<0.95. Check every U undo at every layer, projection undo and K+V equality to full U throughout suffix and final scores.",
    "projection": "Use the unmodified receiver trajectory at U and transplant only raw projections for U. K and V separately at 27+31. Compare V against no swap, K, rotated V, wrong V and later indexed 35+39 V. Test both directions on target win and margin. Evaluate K contrasts separately. Adjacent linear layers lack those projections and are state controls. Test three-layer V versus K, and V versus K at 35 with both earlier transfers present, separately from main claims.",
    "preservation": "Independent from superiority. Within each list and each direction require a margin loss <=1 logit versus both projections and preservation of every targeted unique win. Joint rate must exceed 80% of all lists in both cohorts. Test pair and triple separately. A logit is a factor e in relative odds. Thresholds define operational tolerances, not equivalence. Also report exact score matches.",
    "statistics": "Signed unique win (+1 else -1) and winning margin against strongest competitor. All four strata of 24 and adjusted one-sided stratified paired bootstrap lower bounds must exceed zero after subtracting any threshold. Tail 0.025/256 over <=256 tests including both cohorts. Integer convolution of empirical multinomial counts for discrete statistics, no Monte Carlo. Margins use 1.2M draws per seed for two fixed seeds and require both bounds positive. No selection of passing rows, no pooling. Non-prespecified cuts are descriptive.",
    "seeds": SEEDS,
    "primary": PRIMARY,
    "second": SECOND,
    "projection_paths": PROJECTIONS,
    "secondary": CORE,
    "arms": ARMS,
    "calibration": old.RULES["calibration"],
    "family": FAMILY,
    "draws": DRAWS,
    "random": RANDOM,
}


def history():
    seen = old.history()
    found = []
    for s in range(280456, max(SEEDS) + 1):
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
    check(found == list(SEEDS) and len(seen) == 11088, "historical identities")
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
                    f"trio-{seed}-{k}-{j}",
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
