"""219 and 220. One recipient, two arithmetic conditions and one sensitivity check."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight, region_audit, spacing_inputs
from experiments.cale import loads_plan as prior
from experiments.cale.causal_stats import check

ROOT = Path(__file__).parent
COHORTS = {"219": (280394, 280396), "220": (280397, 280405)}
SEEDS = {
    s: f"hinge-{g}{letter}"
    for g, seeds in COHORTS.items()
    for s, letter in zip(seeds, "ab", strict=True)
}
MODES = ("solo", "split", "batch")
ROWS = (0, 1, 2, 4, 5)
L, U, V, W = [-40, -33], [-39], [-32], [-25]
CORE = ("l", "lu", "lv", "u.block", "u.keep")
SITE = ("l", "u", "v", "lu", "lv", "lw", "rot0", "rot1", "suffix", "neutral")
AUX = tuple(
    f"{tag}.{arm}" for tag in ("reverse", "second") for arm in ("l", "lu", "lv")
)
PATH = tuple(f"{site}.{arm}" for site in "uvw" for arm in ("block", "keep")) + tuple(
    "u." + key for key in ("block0", "block1", "keep0", "keep1", "rescue", "revert")
)
RULES = {
    "revision": preflight.REVISION,
    "selection": "First four 48-list seeds after 280393 with no repeated sorted number sets over all 9552 prior lists or each other. 219 discovery and 220 independent replication, neither used to tune the other. One 94-token ascending first-slot comparison per list. Retain all lists.",
    "design": "Six letter pairs x two tail orders x two cues in every 24 lists. Target 0, label donor 1, same-answer tail reversal 2, reverse 1 from 0, requested number second 4 from 5. Same opposing-cue seven peer IDs for every batch in a list. Patch only row zero. All positions zero-based from end, at decoder outputs.",
    "modes": "Run solo from embedding to score. Independently split the first 94 routed tokens from the other seven rows at every expert layer, keeping the rest batched. Ordinary batch is descriptive on the five core interventions only.",
    "native": "Before edits require both solo and split in both cohorts: >=72/96 unique correct in each of 0,1,2,4,5, >=64 joint unique correct in each pair 01,02,45 and positive tests for each cell on margin and signed choice. If any fail, stop. Replay all native logits exactly in edit jobs.",
    "site": "At output 23 copy L and/or U,V,W from 1 to 0. Require LU selects new target and beats L,U,LV,LW and each direction rotation on L at U, on both metrics. Require positive LU-L-U+native interaction on new minus old logit. Separately require suffix [-40:] from 1 to select new, suffix from 2 to retain old and L to retain old. Report V alone, reverse and second-slot L LU LV descriptively.",
    "path": "At output 24 use only A=F24(L), B=F24(LU). Block copies one position A into B, keep copies B into A. U keep must select new and exceed L, V/W keep and both keep rotations for new. U block must select old and exceed LU, V/W block and both block rotations for old. Both metrics. Require exact restoration of tensors and scores to B after U block, A after U keep. Claim path only with site and checks. Report joint transitions on all lists and L-old LU-new subset.",
    "controls": "Two sign-corrected within-magnitude permutations per U intervention. Require nonzero norm, relative norm error <=1e-9, |cosine|<0.95 for both in every list. Measure prefix differences rather than imposing equality: routed BF16 can couple positions within a single sentence too.",
    "tests": "Each contrast separately per 96-list cohort per primary mode. Require all four positive 24-list means and positive 0.025/2048 lower empirical quantile using spacing_data.tests with 100000 stratified replicates. Margin against strongest other answer, signed choice +1 for sole target win, -1 otherwise. No pooling. No claim about a learned symbol, weight, edge or general intelligence.",
    "arms": [list(x) for x in (MODES, ROWS, L, U, V, W, CORE, SITE, AUX, PATH)],
}


def history():
    seen = prior.history()
    check(len(seen) == 9552, "history")
    for seed in SEEDS:
        region_audit.include(seen, prior.prev.first.old.prior.layout_rows(seed))
    check(len(seen) == 9744, "new lists")
    return seen


def generate(seed):
    check(seed in SEEDS, "panel")
    source = prior.prev.first.old.prior.layout_rows(seed)
    rows = []
    for k in range(48):
        pair = ("AB", "AC", "AD", "BC", "BD", "CD")[k % 6]
        rest = "".join(c for c in "ABCD" if c not in pair)
        for j in range(16):
            slot, cue = (j >> 2) & 1, ((k // 12) & 1) ^ (j >> 3)
            tail = rest[::-1] if ((k // 6) ^ (j >> 1)) & 1 else rest
            row = spacing_inputs.frame(
                source, k, k, cue, slot, pair + tail, j & 1, -1, f"hinge-{seed}-{k}-{j}"
            )
            check(row["options"][slot] == row["list"][-1 if cue else 0], "answer")
            rows.append(row)
    return rows


def layout(k, r, mode):
    check(k in range(48) and r in ROWS and mode in MODES, "layout")
    return [16 * k + r] + (
        [] if mode == "solo" else list(range(16 * k + 9, 16 * k + 16))
    )


def contract(seed, rows, info):
    return {
        "seed": seed,
        "rows": lab_plan.digest(rows),
        "inputs": info,
        "task": lab_plan.digest(RULES),
        "batches": lab_plan.digest(
            [layout(k, r, m) for k in range(48) for m in MODES for r in ROWS]
        ),
    }


def tokens(seed, tok):
    rows = generate(seed)
    ids, info = spacing_inputs.encode(rows, tok)
    for k in range(48):
        group = ids[16 * k : 16 * k + 16]
        check(len(set(map(tuple, group))) == 16, "duplicates")
        check(
            [
                j - 94
                for j, (a, b) in enumerate(zip(group[0], group[2], strict=True))
                if a != b
            ]
            == [-26, -19],
            "neutral",
        )
        check(all(tok.decode([group[0][pos]]) == "]" for pos in U + V + W), "brackets")
    return ids, contract(seed, rows, info)


def inputs():
    data = preflight.read(ROOT / "hinge-inputs.json")
    check(
        lab_plan.digest(data)
        == "2ac38b5d9d372ea440a89df8f34ddc1293846213ebff1eebda3be9e3682c7bb9",
        "input signature",
    )
    return data


if __name__ == "__main__":
    history()
    with redirect_stdout(sys.stderr):
        tokenizer = preflight.check_tokenizer(Path(sys.argv[1]))
    print(json.dumps({s: tokens(s, tokenizer)[1] for s in SEEDS}, indent=2))
