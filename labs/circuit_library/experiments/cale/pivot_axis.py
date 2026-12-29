"""324–325. A rank-one hypothesis for the causal V contribution at the next site."""

import hashlib
import itertools
import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_permute as prior
from experiments.cale.causal_stats import check

ROOT = prior.ROOT
GROUPS = ("324", "325")
LAYERS = prior.LAYERS
ORDER = prior.prior.order
PAIRS = ("BT", "DR", "FP", "HN")
SEEDS = (281557, 281561, 281579)
FAMILY = 256
TREAT = ("only", "minus", "erase", "preset")
ARMS = (
    "clean",
    "full",
    *TREAT,
    "refill",
    *(name + "." + ctrl for name in TREAT for ctrl in ("rotate", "other")),
    "undo",
)
I = {a: i for i, a in enumerate(ARMS)}
PAST = prior.PAST + [[w for pair in g for w in pair] for g in prior.panels()]
TEMPLATE = ORDER.CONDITIONS["copy"]


def samples():
    """No shared unordered prefix, including across contrasts and calibration."""
    remaining = sorted(set("BCDEFGHIJKLMNOPQRSTUVWXYZ") - set("".join(PAIRS)))
    pool = [w for w in itertools.combinations(remaining, 3) if w[-1] >= "W"]
    used = {frozenset(w) for group in PAST for w in group}
    panels = []
    for seed, size in zip(SEEDS, (16, 24, 24), strict=True):
        rng = random.Random(seed)
        rng.shuffle(pool)
        group = []
        for letters in PAIRS:
            for _ in range(size):
                prefix = "".join(rng.sample(pool.pop(), 3))
                pair = [prefix + c for c in letters]
                for w in pair:
                    check(frozenset(w) not in used, "overlap")
                    used.add(frozenset(w))
                group.append(pair)
        panels.append(group)
    return panels


PLAN = {
    "parent": lab_plan.digest(prior.PLAN),
    "report": "f979d02acf31d57ea60fe9996cddf7629d7fb0d881ca77cc8dc1a7f6455407ea",
    "groups": GROUPS,
    "seeds": SEEDS,
    "panels": samples(),
    "pairs": PAIRS,
    "layers": LAYERS,
    "template": TEMPLATE,
    "arms": ARMS,
    "family": FAMILY,
    "question": "Is there a context-general, letter-pair-specific causal component in the -3 V contribution to the -2 write? Keep the recipient cue fixed, toggle only the last character. Test each direction separately. English first is a negative-task monitor, not a donor or a scoring filter.",
    "sampling": "Calibration uses 16 paired prefixes per contrast. Each test cohort has 24 different paired prefixes per contrast. One unique unordered prefix is the bootstrap unit. No old sets. Prefixes include at least one W/X/Y/Z, absent from previous B through V sampling. None contain a tested target. All 512 lists are used. Gate both clean layouts, roles and cues as before. Calibration is identical on each shard and checked by hash.",
    "basis": "At each of six layers calculate w = postactivation V at -2 minus its value with the lag-one coefficient deleted on identical input. At calibration only, last cue only, fit the unit direction of the difference of the two mean w vectors and their midpoint projection. Independently decode which letter was present by this one coordinate on both test cohorts. No adjustment to weights or test-time fitting.",
    "transfer": "From clean paired rows, change only -3 prefilter V to that of the other last letter under the SAME instruction. Verify loss of this contribution after lag-one removal. At -2 only, compare this full edit to just its projection on the calibration direction and to its orthogonal remainder (minus). Erase the current w coordinate to the calibrated midpoint without accessing the other list. Preset it to the opposite mean or refill after erasure to the original label's mean. Preset and refill use the known experimental labels. Test a direction at a time jointly at all six layers. Earlier states up to -3 stay unchanged. No resets of subsequent states.",
    "controls": "Per-layer BF16 length-matched distractors along a right-angle rotation or the next contrast's fitted direction orthogonalized against the primary. Compare minus to perturbations starting from full, others from clean. Verify realized length within 3% and |cosine to axis|<.03, except vectors below 0.002 times the origin norm where absolute length error and axial leakage must each be <=0.002 times that norm. No example exclusions. Require exact undo of local erasure via checkpoint reload and restoration of all hidden rows and stored logits, also verify complement recombination to the full value.",
    "tests": "For both role directions use strict whole-vocabulary wins and margin to strongest other token. Full must reduce the original answer and raise the paired absent letter versus clean and natural. Only and preset must do both versus clean, natural and the stronger of their two controls per item. Minus must reduce the transferred answer and recover the original over full and both matched controls (stronger per item). Erase must reduce original vs clean, natural and stronger matched control. Refill must recover vs erase. Separate signed-stratum test of probe accuracy above chance per layer for last cue. Compare last vs first cue donor gain over clean for full, only and preset. Test last-cue signed threshold distances vs zero and vs first cue separately per layer. One-sided .025/256, exact discrete bootstrap or two 1.2M stratified margin resamples. All four strata and both separately analyzed cohorts must pass under both directions for a replicated verdict. Gate transfer deletion on full. Require erasure plus refill for native causal use. Probe, sufficiency, necessity for transfer, cue specificity and native use are separate claims. No equivalence from null results.",
}


def inputs(tok):
    words = [w for group in samples() for pair in group for w in pair]
    seq, meta = ORDER.prepare(tok, words, TEMPLATE)
    check(len(seq) == 512 and meta["length"] == 61 and meta["cue"] == -20, "alignment")
    for group in samples():
        for a, b in group:
            for x, y in zip(seq[a], seq[b], strict=True):
                check([i for i in range(61) if x[i] != y[i]] == [52], "one letter")
    return seq, {"plan": lab_plan.digest(PLAN), "meta": meta}


def frozen():
    check(
        hashlib.sha256((ROOT / "pivot-permute.json").read_bytes()).hexdigest()
        == PLAN["report"],
        "prior study",
    )
    meta = preflight.read(ROOT / "pivot-axis-inputs.json")
    check(meta["plan"] == lab_plan.digest(PLAN), "axis plan")
    return meta


def metadata(job):
    check(job in range(3), "job")
    return {
        "job": job,
        "input": lab_plan.digest(frozen()),
        "plan": lab_plan.digest(PLAN),
        "pairs": [g[job::3] for g in samples()[1:]],
        "arms": list(ARMS),
    }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, m = inputs(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(m, indent=2))
