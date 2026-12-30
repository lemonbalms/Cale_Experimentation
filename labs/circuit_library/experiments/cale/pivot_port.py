"""Hold out two groups of 72 stems before natural propagation through the selected site."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_ledger as ledger
from experiments.cale.causal_stats import check

f = ledger.f
p = f.p
ROOT = f.ROOT
PANELS = ("JB", "JD")
FRAMES = f.FRAMES
N = 72
SEED = 281897
SITE = "38.attention"
ARMS = ("pair", "other", "value", "gain", "undo")
SCORES = ("clean", *ARMS, *f.SCORES[6:])
PLAN = {
    "selection": SITE,
    "discovery": ledger.spec(),
    "seed": SEED,
    "panels": PANELS,
    "arms": SCORES,
    "frames": FRAMES,
    "inputs": "New distinct prefixes and five-letter sets excluding all through 384. Sample 72 per group uniformly within the overlap and exclusive pools subject to allocation. Each GPU handles 24 fresh pairs, then eight calibration pairs from 383 to fill the arithmetic grid. Exclude all calibration rows before inference statistics. Verify clean states across 17-row permutation in every layer.",
    "patch": "Exchange only the actual final-token injection, value times four gains, from the winning site of 385. Recompute every later operation. Compare a random sign-reflection control seeded as in 384, matched on each realized BF16 coordinate change in the post-addition residual. Also exchange just value and just gains descriptively. Cancel by reciprocal swap before addition. Require native states and logged scores exactly recovered.",
    "path": "Same outcome definitions and controls as 384 for movement, intervention, insert and repair in original arithmetic. For source reflection require absolute pooled cosine <=0.20 for the J rows per cell. No source relative displacement above 3 percent. Preserve all ties and zero mediator effects. Strict correctness is a separate endpoint.",
    "statistics": "Apply all 44 score and 6 paired sign tests per panel per last instruction of 384 with family 512, 1.2M resamples for each of the same two seeds, now with three independent 24-pair blocks per panel. All block means and both one-sided bounds must be positive. Clean eligibility at least 60 of 72 per ending, at least 17/24 correct and positive margin in every block. Require both prompts and both panels independently. No second site if it fails.",
}


@lru_cache(maxsize=1)
def pairs():
    seen, used = f.d.history()
    for row in f.d.pairs() + f.pairs():
        seen.add(frozenset(row[0][:4]))
        used.update(map(frozenset, row))
    check((len(seen), len(used)) == (13845, 22720), "prior inventory")
    pools = [
        {
            t
            for t in itertools.combinations(p.task.ABC, 4)
            if set(t).isdisjoint(panel)
            and frozenset(t) not in seen
            and all(frozenset((*t, c)) not in used for c in panel)
        }
        for panel in PANELS
    ]
    rng = random.Random(SEED)
    # Rejection-sample before scoring. Even different prefixes can yield
    # the same unordered five-letter set across the B and D panels.
    for _ in range(10000):
        common = rng.sample(sorted(pools[0] & pools[1]), 62)
        result = []
        for i, letters in enumerate(PANELS):
            shared = common[:21] if i == 0 else common[21:]
            stems = shared + rng.sample(
                sorted(pools[i] - pools[1 - i]), N - len(shared)
            )
            rng.shuffle(stems)
            for t in stems:
                start = "".join(rng.sample(t, 4))
                result.append([start + end for end in rng.sample(letters, 2)])
        if len({frozenset(w) for pair in result for w in pair}) == 4 * N:
            return result
    raise ValueError("cannot separate the panels")


def layout(job):
    check(job in (0, 1, 2), "worker")
    rows = []
    for i, label in enumerate(PANELS):
        new = pairs()[i * N + job : (i + 1) * N : 3]
        padding = f.d.pairs()[i * 96 + job : i * 96 + job + 24 : 3]
        check(len(new) == 24 and len(padding) == 8, "strata")
        for frame in FRAMES:
            rows.append(
                {
                    "panel": label,
                    "frame": frame,
                    "words": [w for pair in new + padding for w in pair],
                }
            )
    return rows


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "index": f.spec()["index"],
        "rows": lab_plan.digest(pairs()),
        "layouts": [lab_plan.digest(layout(j)) for j in range(3)],
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
