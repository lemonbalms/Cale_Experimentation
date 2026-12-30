"""Trace heads 18/19 through the last shared expert on previously unused J/L and J/M pairs."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_duet as d
from experiments.cale.causal_stats import check

p = d.p
ROOT = d.ROOT
SEED = 281849
PANELS = ("JL", "JM")
HEADS = {"pair": (18, 19), "other": (28, 29), "h18": (18,), "h19": (19,)}
ARMS = ("pair", "other", "h18", "h19", "undo")
FRAMES = p.FRAMES
MODES = ("insert", "repair")
COMPONENTS = ("gate", "up", "both", "gate186", "mirror")
MATCHED = ("pair", "other")
SCORES = ("clean", *ARMS) + tuple(
    f"{a}.{m}.{k}" for a in MATCHED for m in MODES for k in COMPONENTS
)
PLAN = {
    "prior": d.spec(),
    "seed": SEED,
    "panels": PANELS,
    "frames": FRAMES,
    "sites": [34, 39, 241, 186],
    "heads": HEADS,
    "scores": SCORES,
    "sampling": "Exclude all earlier stem sets and five-letter sets including 383. Random unseen J/L then J/M stems, 96 distinct stems per panel. Randomize row order within pair. Reuse all three 64-token requests, 64x64 constant expert grids and 17-row state rotation. Count stems only.",
    "source": "At the answer position swap the two natural post-gate linear attention heads 18 and 19 in layer 34 just before out_proj. Replay heads 28 and 29 separately and match their projection displacement per recipient within 3 percent after BF16 rounding. Also swap h18 and h19 singly for attribution. Undo by swapping the main pair back. Require identical other token states and restored downstream states through layer 39, including all original scores.",
    "readout": "Keep the original and intervened final 39 contexts. For each swap, measure movement of the activated gate toward its clean paired value for each pair, by the sum of signed inner products divided by the sum of squared differences (report pooled ratio; test raw numerator). Test similarity to paired gate only for the actual pair against the matched other. Compare by same-row paired differences. No selection on output.",
    "path": "Insert the responding gate factor at index 241 alone in the original context. In the intervened context restore just that clean gate. Hold the local up value fixed in both. Repeat with up alone, the product of both and gate 186. For gate 241 also match actual shared output distance by reflecting a fixed random half of coordinate deltas about the unmodified vector wherever the BF16 reflection is exact. Require identical norm, and absolute pooled cosine <=0.20 per tested J subset. Do not discard zero movements.",
    "tests": "Within each last prompt and alphabet require clean eligibility as in 383, all four block means and two 1.2M stratified bootstrap lower bounds positive at .025/512. Require each panel independently. For J test loss of lead and loss in J minus partner, positive and larger than matched heads, for total, gate insertion and repair (sign reversed for repair). Require the gate effects also exceed the 186 gate and equal-distance reflections. Gate movement requires positive signed numerator and positive difference vs matched. Joint mechanism requires source, movement and both path tests. Test up and product separately versus zero and matched heads. Test cue dependence by subtracting first-prompt differential, raw and matched-adjusted, for total and both gate paths. Single-head coefficients and partner responses are descriptive. Never assume additivity. Count strict losses and gains with paired one-sided sign tests against own base and matched head effects on comparable base-correct (base-wrong for repair) items, never count a tie as correct. Do not pool to rescue a failure.",
}


@lru_cache(maxsize=1)
def pairs():
    seen, used = d.history()
    for row in d.pairs():
        seen.add(frozenset(row[0][:4]))
        used.update(map(frozenset, row))
    check((len(seen), len(used)) == (13653, 22336), "prior sets")
    rng = random.Random(SEED)
    result = []
    for letters in PANELS:
        available = [
            s
            for s in itertools.combinations(p.task.ABC, 4)
            if set(s).isdisjoint(letters)
            and frozenset(s) not in seen
            and all(frozenset((*s, c)) not in used for c in letters)
        ]
        check(len(available) >= 96, "fresh pairs")
        for s in rng.sample(available, 96):
            first = "".join(rng.sample(s, 4))
            row = [first + c for c in rng.sample(letters, 2)]
            result.append(row)
            seen.add(frozenset(s))
            used.update(map(frozenset, row))
    return result


def layout(job):
    check(job in (0, 1, 2), "worker")
    return [
        {
            "panel": label,
            "frame": frame,
            "words": [
                w for pair in pairs()[i * 96 + job : (i + 1) * 96 : 3] for w in pair
            ],
        }
        for i, label in enumerate(PANELS)
        for frame in FRAMES
    ]


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(pairs()),
        "index": d.spec()["index"],
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
