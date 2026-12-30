"""Freeze unseen lists before building an independent rank-one direction per letter."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_rescue as prev
from experiments.cale import pivot_tally as tally
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
S = prev.screen
SEED = 281791
LOCAL_DOSE = {
    "reason": "A separate local comparison at 39 failed the existing five-step length match on all three workers. No test scores were exported. The 34 head check and both eligibility thresholds remain unchanged.",
    "rule": "Apply the same 18-step scalar bisection to the local control around the unmodified output. Use the measured target displacement. Preserve all cases and withhold the group when the actual maximum error exceeds 3 percent.",
}
DOSE = {
    "reason": "All three first attempts stopped on a BF16 displacement outside 3 percent. No test scores were exported. Keep all rows and the original gate.",
    "rule": "At 39 choose the closest rounded displacement length along each fixed clean-to-code ray. Start with the original dose, then bisect [0, 2] for 18 steps. Preserve the code, control, reverse and every provisional dose. Use no logits for selection. Any remaining violation fails the gate.",
}
TRAIN = ("NABC", "NDJK", "NLMF")
FAMILIES = ("ABCD", "JKLM")
LETTERS = "".join(FAMILIES)
ARMS = (
    "clean",
    "edit",
    "drop",
    "control",
    "control.drop",
    "free",
    "free.drop",
    "local",
    "local.control",
    "code",
    "code.control",
    "reverse",
    "remove",
    "remove.control",
    "restore",
    "undo",
)
PLAN = {
    "seed": SEED,
    "training": TRAIN,
    "testing": FAMILIES,
    "arms": ARMS,
    "parent": lab_plan.digest(tally.PLAN),
    "population": "Reserve 32 calibration stems then independent cohorts A and B of 96 new stems. Exclude earlier unordered four-letter lists, five-letter stems and all screened five-letter sets plus every possible BCD companion of the earlier A screen. Share no letter sets across partitions. Retain failed and tied baselines.",
    "fixed": "Compute the selected expert responses at 64 token positions for every expert. Check all 40 native states under a permutation of the 64 prompts and exact equality of recorded native and in-batch clean scores. Repeat the established 34-layer head intervention, matched control, attention, six layer omissions and restorations.",
    "calibration": "At layer 39 collect shared output deltas before scalar gating, conditional on recipient N only and each A-D or J-M donor. Estimate one arithmetic mean per letter across the 32 stems for target heads and matched control separately. Center each bank across eight letters. Normalize all sixteen directions to the same length, the mean centered norm of the eight target means. No fitting to scores. F is padding. Require identical code hashes on all three workers.",
    "test": "Three cyclic rotations within each test quartet. At 39 hold the recipient residual, selected experts, gate and four gains fixed. In clean background graft the local shared output, control output matched in displacement, or the out-of-sample direction, control direction or sign reversal. On the edited background remove only the orthogonal projection of the shared delta onto its assigned letter direction or control direction. Restore live vector and undo. Report the independent effect of clamping shared output in free attention.",
    "outcome": "For each recipient average over all three rotations the change in the assigned donor score minus the mean of the other two non-answer rivals. Average four recipients within a stem, retain separate ABCD and JKLM strata. Compare top-one decisions, losses and recoveries against the clean row. Ties are not wins. Count unique stems and distinct prompts separately from rotated trials.",
    "gates": "Each cohort of 96 requires all four blocks of 24 with >=17 correct and a positive mean correct lead, and >=80/96 correct, for each ending letter. Require equality of the native and clean rows and <=3% displacement mismatch. Each criterion must pass both prompt families in both cohorts. Use both 1.2M stratified lower bounds at .025/512 and positive means in every block. Never replace failed items.",
    "claims": "Conditional response requires edit > 0, edit > control, edit minus drop > 0 and greater than the corresponding control difference. Free attention requires free > 0 and free minus free.drop > 0. Local sufficiency requires local > 0 and local > matched local control. Transfer requires code > 0 and code > control and reverse, plus reverse < 0. Alignment requires edit > remove and remove.control > remove, and successful transfer. Score contrasts do not establish reliable error repair. Record correct, lost, gained and tied for every condition.",
}


def inventory():
    stems, used = S.inventory()
    legacy, _ = S.prev.prev.old.history()
    for panel in S.prev.prev.old.PLAN["panels"]:
        for four in panel:
            legacy.update(map(frozenset, four))
    panels, pool = S.panels()
    for panel in panels:
        for group in panel:
            for quartet in group:
                stems.add(frozenset(quartet[0][:4]))
                used.update(map(frozenset, quartet))
    for panel in pool:
        for group in panel:
            stem = group[0][:4]
            stems.add(frozenset(stem))
            used.update(frozenset(stem + c) for c in "ABCD")
    check((len(legacy), len(stems), len(used)) == (11224, 3680, 17024), "predecessors")
    return legacy | stems, used


@lru_cache(maxsize=1)
def panels():
    excluded, words = inventory()
    rng = random.Random(SEED)

    def pool(ends):
        return [
            s
            for s in itertools.combinations(S.ABC, 4)
            if set(s).isdisjoint(ends)
            and frozenset(s) not in excluded
            and all(frozenset((*s, c)) not in words for c in ends)
        ]

    train = pool(LETTERS + "NF")
    check(len(train) == 217, "calibration pool")
    output = []
    for t in rng.sample(train, 32):
        stem = "".join(rng.sample(t, 4))
        excluded.add(frozenset(stem))
        for q in TRAIN:
            row = [stem + "N", *(stem + c for c in rng.sample(q[1:], 3))]
            words.update(map(frozenset, row))
            output.append(row)
    test = pool(LETTERS)
    check(len(test) == 371, "unseen pool")
    result = [output, [], []]
    for i, t in enumerate(rng.sample(test, 192)):
        stem = "".join(rng.sample(t, 4))
        for q in FAMILIES:
            row = [stem + c for c in rng.sample(q, 4)]
            result[1 + i // 96].append(row)
    return result


def assigned(job):
    check(job in (0, 1, 2), "worker")
    return [i for i in range(480) if i < 96 or ((i - 96) // 2) % 3 == job]


def layout(job):
    rows = [r for panel in panels() for r in panel]
    return [rows[i] for i in assigned(job)]


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "rows": lab_plan.digest(panels()),
        "index": prev.references()["index"],
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
