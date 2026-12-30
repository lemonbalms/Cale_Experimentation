"""Fixed two-channel transfer across cues, perturbation doses and native readouts."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_juniper as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES, CAL = old.ROOT, old.PRIOR, old.FRAMES, old.CAL
NATIVE, FULL = old.NATIVE, "15"
SEED, FAMILY = 293141, 65536
IDS = (58, 82)
PANELS = ("primary", "repeat", "BD")
DOSES = ("pulse", "reverse", "core", "cross")
SOURCES = tuple(k + tag for k in DOSES for tag in ("", ".plus", ".minus"))
ARMS = (NATIVE, FULL, *SOURCES)
FACTORS = ("58", "82", "pair")
MASKS = {"58": [58], "82": [82], "pair": [58, 82]}
EDITS = old.EDITS
PLAN = {
    "index": 469,
    "inputs": SEED,
    "ids": IDS,
    "masks": MASKS,
    "calibration": CAL,
    "family": FAMILY,
    "questions": FRAMES,
    "arms": ARMS,
    "panels": PANELS,
    "469": "Two independent 96-stem panels, third 96 with both B and D in positions two to four. All AC pairs, new unordered five- and six-letter sets and middles. All C recipients, four wordings of first and last. No correctness conditioning. Repeat fixed {58,82} insertion and removal under +36 on AC in 38 bypass streams 0 and 2, 38 MLP held native, both 39 edges. Keep outer gate, routes, residual addition and gain at 39 native. Transfer neither, either, both, all products or all except pair. Compare to two rotations each at input, output row and (opening only) MLP write. S=C(original)-C(protected).",
    "470": "Locate the cue-dependent reversal. Cross the donor's two product changes from first and last with both native host backgrounds, by adding the donor difference and BF16 rounding at the destination. Repeat for both upstream nulls and rotate each opening at destination. Require the sign to follow the donor for both host cues, including borrowed changes, plus matched geometry and pooled relative transfer error <=.05 by worker and ending. Measure individual SiLU, up and product values and readout projections on each down column. Compare changes projected before mixing, with native RMS and gates, after full mixer and at the actual edited rows. Distinguish projection diagnostics from causal swaps. Report two-product nonadditivity separately.",
    "471": "Compare +36, -36, natural paired A minus C dose and the other cue's matched natural dose on the same axis, preserving the native 38 MLP. Verify the exact requested step, realized projections, sizes, shared lists and input rotations. Require separate positive first and negative last for +36, test both directions on other doses. Assess response to swapping only cue-specific dose, and effect of swapping only product donor. Never pool cues, doses or panels as independent observations.",
    "472": "At the native decoder measure full-vocabulary margin of the requested answer, C, C-A and strict wins. Test pair insertion and a second native context removing those products from a full donor-product change. Assess undo and matched controls. Also restore only these two products inside a fully propagated 38 pulse including 38 MLP, with other 39 inputs and writes live. Compare actual original logit, correct margin and strict wins against two write rotations and two upstream rotations. Separate native behavior from sensitivity to C-row modification.",
    "rules": "Sign tests in each direction, omit ties, p<.025/65536, net positive in each consecutive group of 24, all four wordings. Require both standard panels separately. Third panel is a scope check. Geometry gates on pooled workers by ending at .05 absolute cosine and length error, old eligibility on first and last, and the 453 clean preservation and row geometry criteria. For S require excess over both absolute row and upstream nulls plus write rotations for openings. For native comparisons require upstream and where available write controls, no C-row control. Descriptive intervals resample stems, keep wordings paired. Never claim necessity from the edit.",
}


@lru_cache(maxsize=1)
def history():
    five, six, mid = map(set, old.history())
    for pair in old.pairs():
        for w in pair:
            five.update([frozenset(w[:-1]), frozenset(w[1:])])
            six.add(frozenset(w))
            mid.add(frozenset(w[1:5]))
    check(tuple(map(len, (five, six, mid))) == (38069, 20448, 2592), "history")
    return tuple(map(frozenset, (five, six, mid)))


@lru_cache(maxsize=1)
def pairs():
    five, six, mid = map(set, history())
    rng = random.Random(SEED)
    rows = []
    alphabet = "EFGHIJKLMNOPQRSTUVWXYZ"
    for panel in PANELS:
        markers = ["BD"] if panel == "BD" else ["B", "D"]
        pool = [
            tuple(m) + abc
            for m in markers
            for abc in itertools.combinations(alphabet, 4 - len(m))
        ]
        rng.shuffle(pool)
        size = len(rows)
        for middle in pool:
            if frozenset(middle) in mid:
                continue
            v = rng.sample(middle, 4)
            if v[-1] in "BD":
                j = next(i for i, x in enumerate(v) if x not in "BD")
                v[j], v[-1] = v[-1], v[j]
            for start in rng.sample(alphabet, len(alphabet)):
                if start in v:
                    continue
                base = start + "".join(v)
                pair = [base + c for c in "AC"]
                f = {frozenset(q) for w in pair for q in (w[:-1], w[1:])}
                s = {frozenset(w) for w in pair}
                if f.isdisjoint(five) and s.isdisjoint(six):
                    rows.append(rng.sample(pair, 2))
                    mid.add(frozenset(v))
                    five.update(f)
                    six.update(s)
                    break
            if len(rows) == size + 96:
                break
        check(len(rows) == size + 96, "new backgrounds")
    return rows


@lru_cache(maxsize=1)
def spec():
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-juniper-inputs.json").read_bytes()),
        "previous manifest",
    )
    return {
        "index": ref["index"],
        "block": 0,
        "plan": lab_plan.digest(PLAN),
        "previous": lab_plan.digest(ref),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
