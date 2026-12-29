"""251/252. Cross source, destination, slot and position in two fresh cohorts."""

import itertools
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight, recombine_plan, spacing_inputs
from experiments.cale import locus_plan as old
from experiments.cale import locus_redirect as pilot
from experiments.cale.causal_stats import check

ROOT = old.ROOT
GROUPS = {"251": (280477, 280484), "252": (280485, 280489)}
SEEDS = {
    s: f"crossing-{g}{i}"
    for g, pair in GROUPS.items()
    for i, s in zip("ab", pair, strict=True)
}
PAIRS = ("AB", "AC", "AD", "CD", "BC", "BD")
ABC = "ABCD"
SWAP = str.maketrans(ABC, "BACD")
ORDERS = []
for flip, back in itertools.product(range(2), repeat=2):
    for pair in PAIRS:
        other = "".join(a for a in ABC if a not in pair)
        ORDERS.append((pair[::-1] if flip else pair) + (other[::-1] if back else other))
MAPS = pilot.MAPS
EDITS = ("write", "sham1", "sham2")
POSITIONS = ("all", "only55", "keep55", "only62")
PILOT = "7a5cf6c2be527ad3488b5faa5f39cfb86a489089c564dd25d708326acf83f542"
RULES = {
    "groups": GROUPS,
    "orders": ORDERS,
    "pilot": PILOT,
    "fit": old.FIT,
    "sites": old.SITES,
    "maps": MAPS,
    "edits": EDITS,
    "positions": POSITIONS,
    "inputs": "First four eligible panels after 280476. Never replace a failed case. Within each 48-list panel use each ordered labeling once per cue. For each list place the correct number in slots 1 and 2, cross first-two label exchange and global A/B exchange. If neither leading letter is A/B add the pair from the last two positions in front. Deduplicate identical prompts. Primary four are slot 1 A,B followed by slot 2 A,B. Within each pair C,D and all numbers are fixed and the same other slot trades A and B.",
    "native": "Before edits use 228 gates on four original and four matched prompts separately. Per cohort at least 72 unique wins per prompt, 64 simultaneous wins per edge (0,1),(2,3),(0,2),(1,3), plus positive signed choices and margins with adjusted lower bounds. Exact common prefixes for every first-two exchange and slot change at all layers. Check every original prompt on replay.",
    "method": "Keep the 237 contrast fit and the twelve 250 physical matrix hashes per site, no new fit. For each map require bit-exact weight recovery, identical hidden outputs for the undo at each layer from 27, and independent equivalence to replacing every projection output. Use two matched matrix controls. At each of 27,31,35 replace just the output at 55, everywhere except 55, or just 62 on each branch's own input. Never change the model files.",
    "test": "One unit per numeric list, four strata of 24 per cohort. Unique logit wins and specified minus best other margin, including all baseline failures. For a matched pair (A,B), average B minus A over CDAB and DCBA, so each source attempts C and D equally. Require a positive first-slot difference raw, after subtracting the native difference, and against each matched sham, separately for each of the four position settings. For full edits also require positive raw contrasts per shared map and per shared destination, C and D separately. A shared destination uses different maps. No individual contrast isolates letter identity from its exchanged distractor.",
    "route": "For each setting also test first slot minus second slot difference relative to clean and both shams. Test all minus keep55, only55 minus only62, only55 minus keep55 and all minus only55 for positive first-slot B-A difference on both metrics raw and after subtracting the corresponding difference of each control. Test a positive full first-slot effect of each of the three individual rules over clean and both shams averaging A,B. Report original retention, the original six-way screen, all 12 source-target cells and both placements separately; descriptive only. No reclassification of pilot.",
    "correction": "Use trio_stats lower tail 0.025/256, integer counts by exact stratified convolution, continuous margins 1200000 draws at each of the two frozen seeds. Lower bounds and all four stratum means must exceed zero in each cohort separately. 16 native + 32 raw/adjusted + 8 shared + 24 slot + 24 position + 18 individual = 122 checks per cohort. 248 follow-ups and any new center calibration will be separate studies, with no retuning here.",
    "draws": old.trio_plan.DRAWS,
    "random": old.trio_plan.RANDOM,
}


def history():
    seen = old.history()
    check(len(seen) == 11472, "earlier lists")
    found = []
    for seed in range(280477, max(SEEDS) + 1):
        try:
            rows = recombine_plan.layout_rows(seed)
        except ValueError as ex:
            if str(ex) not in (
                "overlap with previous state experiment",
                "reused lists",
            ):
                raise
            continue
        keys = {tuple(sorted(r["list"])) for r in rows}
        if len(keys) != 48 or seen & keys:
            continue
        seen.update(keys)
        found.append(seed)
    check(found == list(SEEDS) and len(seen) == 11664, "selection drift")
    return seen


def reference():
    r = preflight.read(ROOT / "locus-redirect.json")
    check(lab_plan.digest(r) == PILOT and r == pilot.main(ROOT), "historical pilot")
    return r["matrices"]


def layouts(order):
    options = [order]
    if set(order[:2]) != set("AB"):
        options.append(order.translate(SWAP))
    if set(order[:2]) == set("CD"):
        options.append(order[2:] + order[:2])
    return options


def matched(rows):
    indices = []
    for slot in (0, 1):
        for letter in "AB":
            choices = [
                i
                for i, r in enumerate(rows)
                if r["slot"] == slot and r["letters"][slot] == letter
            ]
            check(len(choices) == 1, "unique matched prompt")
            indices.append(choices[0])
        a, b = (rows[i] for i in indices[-2:])
        check(
            a["letters"].translate(SWAP) == b["letters"]
            and a["options"] == b["options"],
            "AB counterpart",
        )
    return indices


def generate(seed):
    check(seed in SEEDS, "panel")
    source = recombine_plan.layout_rows(seed)
    result = []
    for k in range(48):
        rows = []
        for order in layouts(ORDERS[k % 24]):
            for slot, swap in itertools.product(range(2), repeat=2):
                rows.append(
                    spacing_inputs.frame(
                        source,
                        k,
                        k,
                        k // 24,
                        slot,
                        order,
                        swap,
                        -1,
                        f"crossing-{seed}-{k}-{len(rows)}",
                    )
                )
        matched(rows)
        check(len({(r["slot"], r["letters"]) for r in rows}) == len(rows), "duplicate")
        result.append(rows)
    return result


def contract(seed, groups, info):
    return {
        "seed": seed,
        "rows": lab_plan.digest(groups),
        "input": info,
        "rules": lab_plan.digest(RULES),
    }


def tokens(seed, tok):
    groups = generate(seed)
    flat, info = spacing_inputs.encode([r for rows in groups for r in rows], tok)
    check(len(flat) == len(set(map(tuple, flat))) == 384, "prompt count")
    ids = []
    for rows in groups:
        seq = flat[: len(rows)]
        flat = flat[len(rows) :]
        for t in seq:
            check(all(tok.decode([t[q]]) == "]" for q in (55, 62)), "markers")
        for offset in range(0, len(seq), 4):
            for i, j, n in old.PREFIXES:
                check(seq[offset + i][:n] == seq[offset + j][:n], "prefix")
        m = matched(rows)
        for a, b in ((m[0], m[1]), (m[2], m[3])):
            diff = [
                i for i, (x, y) in enumerate(zip(seq[a], seq[b], strict=True)) if x != y
            ]
            check(
                diff
                == [54 + 7 * i for i, c in enumerate(rows[a]["letters"]) if c in "AB"],
                "matched swap",
            )
        ids.append(seq)
    return ids, contract(seed, groups, info)


if __name__ == "__main__":
    history()
    reference()
    with redirect_stdout(sys.stderr):
        tok = preflight.check_tokenizer(Path(sys.argv[1]))
    print(json.dumps({s: tokens(s, tok)[1] for s in SEEDS}, indent=2))
