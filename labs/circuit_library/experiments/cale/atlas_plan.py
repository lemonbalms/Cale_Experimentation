"""225 and 226. Frozen differences and independent composition via A."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import bank_transfer as prev
from experiments.cale import lab_plan, preflight, region_audit
from experiments.cale.causal_stats import check

ROOT = Path(__file__).parent
COHORTS = {"225": (280421, 280422), "226": (280424, 280427)}
SEEDS = {
    s: f"atlas-{g}{x}"
    for g, ss in COHORTS.items()
    for s, x in zip(ss, "ab", strict=True)
}
DONORS = dict(zip(SEEDS, (280428, 280431, 280433, 280434), strict=True))
PAIRS = ("AB", "AC", "AD", "BC", "BD", "CD")
WRONG = dict(zip(PAIRS, ("AC", "AD", "AB", "BD", "BC", "CB"), strict=True))
ROWS, JOINT, PREFIXES = prev.ROWS, prev.JOINT, prev.PREFIXES
ARMS = ("add", "minus", "wrong", "rot0", "rot1", *prev.old.PATH)
RULES = {
    "parent": lab_plan.digest(prev.RULES),
    "design": "First eight eligible seeds after 280420. Exclude all 10128 previous sorted number sets. As in 222, one ascending first-slot trial per list, unrelated opposite donor as benchmark. No trimming or tuning. Keep the 94-position expert grid for all singleton runs.",
    "calibration": "Only 222 rows 13 minus 12 at decoder output 23 U. Mean over 16 lists per pair in FP64, store FP32. Seal hashes before fresh baseline. Frozen direct study over 96 lists per cohort. Independent composition study over the 48 non-A trials per cohort, computing XY=AY-AX using only AB AC AD. No normalization of the test vectors.",
    "native": "Before intervention, both cohorts must pass bank_data.grade at each original and pair. Require exact 40-layer shared prefixes for all seven checks. Replay originals exactly. Benchmark the per-item addition separately. Edit computation uses only rows 0,1,4,5 from the recipient and calibration.",
    "site": "Start with L from 1 into 0. Add the vector at U, FP32 then BF16 once. Require L selects old and add selects new. Add must beat L, minus, both rotations and a rescaled same-start wrong-end vector for new. Require wrong norm within 2 percent after casting. Reverse uses negative on L from 0 into 1. Second slot uses positive on L from 5 into 4. Report both descriptively.",
    "retention": "In each cohort require >=80% unique new choices for add, >=80% for paired donor reference, and add rate at most 10 percentage points below reference on the same lists. Empirical tolerance, no equivalence claim. Report discordant counts and per-pair breakdowns.",
    "path": "Independently for each method at output 24, block U must select old and beat add, V/W block and two U block rotations for old. Keep U must select new and beat L, V/W keep and two U keep rotations for new. Require no differences before U, exact tensor and four-score restoration for both. Require site and retention before path claim. For edit, block and keep require 219 rotation criteria.",
    "tests": "Signed unique win and target margin against strongest rival for every test. Four positive stratum means and positive 0.025/2048 lower quantile over 100000 paired resamples within four contiguous strata of 24 (direct) or 12 (composition), default_rng(291953), as in spacing_data. Both cohorts independently. No criterion on closeness of vectors.",
    "wrong": WRONG,
    "arms": ARMS,
}


def history():
    seen = prev.history()
    for s in (*SEEDS, *DONORS.values()):
        region_audit.include(seen, prev.old.prior.prev.first.old.prior.layout_rows(s))
    check(len(seen) == 10512, "history")
    return seen


def methods(pair):
    check(pair in PAIRS, "pair")
    return ("direct", "star") if pair[0] != "A" else ("direct",)


def keys(pair):
    result = {*map(str, ROWS), "l", "second.l", "reverse.l", "paired"}
    for m in methods(pair):
        result.update(m + "." + key for key in ARMS)
        result.update(("reverse." + m, "second." + m))
    return result


def generate(seed):
    return prev.paired_rows(seed, DONORS[seed])


def contract(seed, rows, info):
    return {
        "seed": seed,
        "donor": DONORS[seed],
        "rows": lab_plan.digest(rows),
        "inputs": info,
        "rules": lab_plan.digest(RULES),
    }


def tokens(seed, tok):
    rows = generate(seed)
    ids, info = prev.encode(rows, tok)
    for k in range(48):
        check("".join(rows[k * 16]["letters"][:2]) == PAIRS[k % 6], "label")
    return ids, contract(seed, rows, info)


def inputs():
    obj = preflight.read(ROOT / "atlas-inputs.json")
    check(
        lab_plan.digest(obj)
        == "0336943bd5e5eb25c7b92722f2d63a3d6fa33bba89adb8cfe41a4c947673888c",
        "signature",
    )
    return obj


if __name__ == "__main__":
    from experiments.cale.atlas_calib import inventory

    history()
    with redirect_stdout(sys.stderr):
        tokenizer = preflight.check_tokenizer(Path(sys.argv[1]))
    print(
        json.dumps(
            {
                "calibration": inventory(Path(sys.argv[2]))[2],
                "panels": {s: tokens(s, tokenizer)[1] for s in SEEDS},
            },
            indent=2,
            allow_nan=False,
        )
    )
