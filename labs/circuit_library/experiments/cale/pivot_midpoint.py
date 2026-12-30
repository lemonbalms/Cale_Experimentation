"""344–345. Natural midpoint and antisymmetric signal on fresh lists, no dose."""

import hashlib
import itertools
import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path
from string import ascii_uppercase

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_split as previous
from experiments.cale.causal_stats import check

ROOT = previous.ROOT
LAYERS = previous.LAYERS
PAIRS = ("CW", "MX", "RZ", "AY")
SEED = 281717
GROUPS = ("344", "345")
FAMILY = 512
BLOCKS = {"pair": [18, 19], "h18": [18], "other": [28, 29]}
MODES = ("zero", "mid", "delta", "swap")
ARMS = (
    "clean",
    *(k + "." + m for k in BLOCKS for m in MODES),
    "turn",
    "reverse",
    "undo",
)
I = {arm: i for i, arm in enumerate(ARMS)}


def history():
    old, seen = previous.history()
    for panel in previous.PLAN["panels"]:
        for a, b in panel:
            old.update((frozenset(a), frozenset(b)))
            seen.add(frozenset(a[:3]))
    check((len(old), len(seen)) == (9304, 1376), "history")
    return old, seen


def samples():
    old, seen = history()
    panels = [previous.PLAN["panels"][0].copy(), [], []]
    for pair in PAIRS:
        pool = [
            s
            for s in itertools.combinations(ascii_uppercase, 3)
            if not set(s).intersection(pair)
            and frozenset(s) not in seen
            and all(frozenset((*s, v)) not in old for v in pair)
        ]
        rng = random.Random(SEED)
        for i, s in enumerate(rng.sample(pool, 48)):
            prefix = "".join(rng.sample(s, 3))
            panels[1 + i // 24].append([prefix + c for c in pair])
            old.update(frozenset((*s, v)) for v in pair)
            seen.add(frozenset(s))
    check((len(old), len(seen)) == (9688, 1568), "reused list")
    return panels


PLAN = {
    "audit": "Decompose each actual BF16 pair in FP32. Separately count cancellation in naive FP32 reassembly and rounding of separately written BF16 arms. Reassemble both components in FP64 directly from the source pair for the undo after zeroing and require exact BF16 recovery at every site and all downstream states. Compare the realized control lengths around mid with identical reduction shapes. Test additivity on the actual projected BF16 arms, not on algebraic targets.",
    "contrasts": "For pair and 18 compare each d contrast (mid-clean, zero-delta), each m contrast (mid-zero, clean-delta), and each own penalty (zero-mid, delta-clean) against 28+29. Test cue differences for both paired d and m contrasts. Pair controls must be nonzero, matched and both beat clean on L. Both roles must pass in each cohort. Track joint margin and winner tests separately. No pooled test.",
    "prior": "f3b134a86d0cd8892cbb32563b7d89ddcc6dfb4b0ae6dfaaa2ff0417fa35be48",
    "panels": samples(),
    "pairs": PAIRS,
    "groups": GROUPS,
    "blocks": BLOCKS,
    "seed": SEED,
    "layers": LAYERS,
    "template": previous.PLAN["template"],
    "arms": ARMS,
    "family": FAMILY,
    "why": "In 338–341 swapping the two heads increased relative support for the alternative but disabling them increased own lead. Test a pair-shared offset vs an antisymmetric letter signal, holding all other native paths fixed. No assertion that the midpoint is independent of the unordered pair.",
    "input": "Reuse only the 64 old calibration pairs as sentinel batches to verify fitted hashes and model execution. Nothing fitted enters these interventions. Two new panels, four new contrasts chosen by prefix availability, 24 new triplets each. Both roles and first/last cues. The batch contains all four natural prompts crossed with 16 arms. No edited upstream history.",
    "manipulation": "At final row of layer 34, just before out_proj, x and y are natural gated inputs for the current and paired end letter with identical cue. Keep all excluded heads. Inside a block let m=(x+y)/2 and d=(x-y)/2 in FP32 and round only when writing BF16. Keep 0,m,d,y for each block; clean contains x. Check m,d parity, exact full BF16 reassembly and downstream restoration after zeroing, unchanged prefix and earlier layers. Record the realized projection norms including deviation from additivity. Compare two opposite 90-degree turns of clean-minus-mid around mid, matched in BF16 as 332. Require both existing control checks, nonempty target and no missing changes for control-adjusted decisions.",
    "tests": "Use L=partner last letter minus own last letter and strict partner win. For last cue test the contribution of d supporting own: mid minus clean AND zero minus delta, alongside swap minus mid. For pair and h18 require all three positive and both d comparisons above the corresponding controls on 28+29. Require pair mid-to-clean effect above both matched rotated effects (turn minus clean and reverse minus clean positive). For all blocks test whether adding m reduces own-vs-strongest lead and own wins: zero minus mid, delta minus clean and zero minus clean. Compare first two against 28+29 and require zero beats a separate natural baseline for a shared penalty. Test m on L separately (mid minus zero and clean minus delta). For cue selectivity require paired d and m contrasts stronger for last than first. Test both signs of the L interaction (mid-clean)-(zero-delta) separately. No winner or transfer claim from scores.",
    "decision": "As in 338, require both roles of both panels, the baseline gates in both batches, all four strata with positive means and both one-sided bootstrap lower bounds above zero, with .025/512, 2 x 1.2M stratified draws or exact discrete resampling. Primary joint pair explanation requires controlled d, shared penalty for own lead, and both controlled m effects on L. Singleton and cue tests separate. If any fail retain the simpler replicated contrasts. Numerical gate: projected additive discrepancy norm divided by summed clean-minus-mid and clean-minus-delta norms must be <.05 at every tested row for a near-linear interpretation; causal contrasts remain measurements of actual edits.",
}


def inputs(tok):
    seq, meta = previous.p.prior.prior.prior.ORDER.prepare(
        tok,
        [w for group in PLAN["panels"] for pair in group for w in pair],
        PLAN["template"],
    )
    check(
        len(seq) == 512 and meta["length"] == 61 and meta["cue"] == -20,
        "native alignment",
    )
    for group in PLAN["panels"]:
        for a, b in group:
            for x, y in zip(seq[a], seq[b], strict=True):
                check([i for i in range(61) if x[i] != y[i]] == [52], "token layout")
    return seq, {"plan": lab_plan.digest(PLAN), "meta": meta}


def frozen():
    check(
        hashlib.sha256((ROOT / "pivot-split.json").read_bytes()).hexdigest()
        == PLAN["prior"],
        "previous result",
    )
    meta = preflight.read(ROOT / "pivot-midpoint-inputs.json")
    check(meta["plan"] == lab_plan.digest(PLAN), "midpoint plan")
    return meta


def metadata(job):
    check(job in range(3), "job")
    return {
        "job": job,
        "plan": lab_plan.digest(PLAN),
        "input": lab_plan.digest(frozen()),
        "pairs": [g[job::3] for g in PLAN["panels"][1:]],
        "arms": list(ARMS),
    }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, m = inputs(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(m, indent=2))
