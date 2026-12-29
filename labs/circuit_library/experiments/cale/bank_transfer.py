"""222 and 223. Cross-context transport after suppressing within-sentence load effects."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import hinge_plan as old
from experiments.cale import lab_plan, preflight, region_audit, spacing_inputs
from experiments.cale.causal_stats import check

ROOT = Path(__file__).parent
COHORTS = {"222": (280407, 280408), "223": (280409, 280411)}
SEEDS = {
    s: f"bank-{g}{c}"
    for g, pair in COHORTS.items()
    for s, c in zip(pair, "ab", strict=True)
}
DONORS = dict(zip(SEEDS, (280415, 280416, 280419, 280420), strict=True))
ROWS = (0, 1, 2, 4, 5, 8, 9, 12, 13)
PREFIXES = (
    (0, 1, 54),
    (0, 2, 68),
    (0, 4, 57),
    (1, 5, 57),
    (8, 9, 54),
    (8, 12, 57),
    (9, 13, 57),
)
EXTRA = (
    "same",
    "other",
    "delta",
    "minus",
    "drot0",
    "drot1",
    *("d." + k for k in old.PATH),
)
ARMS = (*old.SITE, *old.PATH, *old.AUX, *EXTRA)
PROBE = "72c26e59e3272e20478f4517e78b7b72e6ffb84d05c8b15f083225cc5ef22b94"
RULES = {
    "parent": lab_plan.digest(old.RULES),
    "reference": PROBE,
    "rows": list(ROWS),
    "prefixes": [list(x) for x in PREFIXES],
    "arms": list(ARMS),
    "sampling": "First eight nonoverlapping 48-list seeds after 280405 excluding all previous 9744 lists. First four for recipients, next four for corresponding donors. Deterministic bipartite match forbids any shared number in each pair. Opposite first/last cue. Same six letter pairs by two orders of the tail by two cue strata per 24 recipients as 219. 222 and 223 each contain 96 pairs, never pooled.",
    "load_replication": "For each new recipient 0 and 1 compare native singleton grouped BF16, reciprocal swap of suffix counts with zero rows and back using own counts after substitution. Require native prefix differences in all lists, exact opposite (swap) and own (back) prefix expert inputs, indices, weights, outputs, layer states and position 53 probes for all 40 layers plus own final scores for back. Evaluate this exact result separately. No repair by omitting cases.",
    "fixed": "Use the 221 fixed 94 by 256 expert grid in singleton mode. Require exact layer outputs at every shared prefix in PREFIXES at all 40 layers. Indicative comparisons of 57 positions include the first letter, closing bracket and space, excluding the first option number. Require 0..54 equal after layer 24 for L vs LU and L vs delta. Require replay of all native fixed-grid scores during edits, and suffix/neutral equality to 1/2. Record differences to the grouped backend separately.",
    "gate": "Before any edits require the fixed-grid 221 eligibility, prefix equality and original accuracy in each cohort. For each row in ROWS >=72 sole correct, for 01,02,45,89,12-13,0-4,1-5,8-12,9-13 >=64 jointly correct. Require positive signed choice and margin tests in each row. Do not edit if an original cohort fails. Keep all cases.",
    "local": "Require all 45 site, control and path contrasts, paired directions, restoration and rotation conditions from 219 on each cohort independently. No changes to positions, signs, original cues or order. The grouped and split arithmetic modes of 219 are not pooled with this fixed-grid test.",
    "representation": "Set L in the recipient as in 219. The donor has unrelated numbers and the opposite cue. Copy donor U at 12 (old first letter, new answer) or 13 (new first letter, old answer) into L. Require same=12 to pick old and other=13 to pick new, and each to beat the other for its target. The 8/12 and 9/13 U values must be exactly invariant despite opposite answer roles. This tests portability of first-letter information, not a concept of correct answer.",
    "additive": "Separately add U13-U12 to the recipient U on L at output 23, in FP32 before casting once to BF16. Require delta to pick new and beat L, minus, and two length-matched rotations for new. Require old to beat new on L. Reuse 219 rotation criteria. Compare the actual additive change with LU-L descriptively. Do not require whole-state replacement for additive transfer or vice versa.",
    "path": "For delta independently apply all 24-layer block and keep tests from 219 with LU replaced by delta, including V,W, both rotations, state and score restoration. Require local replication and additive test to claim this path. All endpoints and tests reported whether or not they pass.",
    "statistics": "For each target comparison require both signed unique choice and margin against strongest rival, positive four 24-pair means and positive stratified 100000-draw 0.025/2048 lower bound from spacing_data.tests. No subsequent threshold changes. Both cohorts required. Descriptive conditional switches never gate a claim.",
}
JOINT = ((0, 1), (0, 2), (4, 5), (8, 9), (12, 13), (0, 4), (1, 5), (8, 12), (9, 13))


def history():
    seen = old.history()
    for seed in (*SEEDS, *DONORS.values()):
        region_audit.include(seen, old.prior.prev.first.old.prior.layout_rows(seed))
    check(len(seen) == 10128, "history")
    return seen


def match(left, right):
    a, b = ([set(x[32 * k]["list"]) for k in range(48)] for x in (left, right))
    owners = {}

    def assign(i, used):
        for d in range(1, 49):
            j = (i + d) % 48
            if j in used or a[i] & b[j]:
                continue
            used.add(j)
            if j not in owners or assign(owners[j], used):
                owners[j] = i
                return True
        return False

    check(all(assign(k, set()) for k in range(48)), "no matching")
    return {k: j for j, k in owners.items()}


def generate(seed):
    check(seed in SEEDS, "panel")
    return paired_rows(seed, DONORS[seed])


def paired_rows(seed, donor):
    a, b = [old.prior.prev.first.old.prior.layout_rows(s) for s in (seed, donor)]
    pairs = match(a, b)
    rows = []
    for k in range(48):
        label = ("AB", "AC", "AD", "BC", "BD", "CD")[k % 6]
        rest = "".join(c for c in "ABCD" if c not in label)
        for j in range(16):
            source, index = (a, k) if j < 8 else (b, pairs[k])
            slot, cue = (j >> 2) & 1, ((k // 12) & 1) ^ (j >> 3)
            tail = rest[::-1] if ((k // 6) ^ (j >> 1)) & 1 else rest
            row = spacing_inputs.frame(
                source,
                index,
                k,
                cue,
                slot,
                label + tail,
                j & 1,
                -1,
                f"bank-{seed}-{k}-{j}",
            )
            check(row["options"][slot] == row["list"][-1 if cue else 0], "target")
            rows.append(row)
        x, y = rows[-16], rows[-8]
        check(not set(x["list"]) & set(y["list"]) and x["cue"] != y["cue"], "source")
    return rows


def contract(seed, rows, info):
    return {
        "seed": seed,
        "donor": DONORS[seed],
        "rows": lab_plan.digest(rows),
        "inputs": info,
        "rules": lab_plan.digest(RULES),
        "joint": [list(x) for x in JOINT],
    }


def tokens(seed, tok):
    rows = generate(seed)
    ids, info = encode(rows, tok)
    return ids, contract(seed, rows, info)


def encode(rows, tok):
    ids, info = spacing_inputs.encode(rows, tok)
    for k in range(48):
        z = ids[16 * k : 16 * k + 16]
        for a, b, n in PREFIXES:
            check(z[a][:n] == z[b][:n], "different prefix")
        check(
            len({tuple(x) for x in z}) == 16
            and all(tok.decode([x[-39]]) == "]" for x in z),
            "tokens",
        )
    return ids, info


def inputs():
    obj = preflight.read(ROOT / "bank-inputs.json")
    check(
        lab_plan.digest(obj)
        == "4a4d881dd007602fd330305179df063ef7aa04265f163f3b548f709882d46312",
        "signature",
    )
    return obj


if __name__ == "__main__":
    history()
    with redirect_stdout(sys.stderr):
        tokenizer = preflight.check_tokenizer(Path(sys.argv[1]))
    print(json.dumps({s: tokens(s, tokenizer)[1] for s in SEEDS}, indent=2))
