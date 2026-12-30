"""Prospective test of column 241 on disjoint J/K minimal pairs."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_quill as p
from experiments.cale.causal_stats import check

ROOT = p.ROOT
COLUMNS = (241, 186)
FRAMES = p.FRAMES
ARMS = (
    "clean",
    "cut",
    "matched",
    "gate",
    "up",
    "both",
    "gate_ctl",
    "up_ctl",
    "both_ctl",
    "restore",
)
SEED = 281833
PLAN = {
    "primary": p.spec(),
    "columns": COLUMNS,
    "arms": ARMS,
    "seed": SEED,
    "origin": "The sixteen 241 losses in 381 all ended in J on the paraphrased request. Treat this observation as discovery. Freeze this new test before reading further responses.",
    "test": "Remove the exact same column 241 or norm control 186 on all 192 new sets with J/K as the final letter. Randomize pair order. Cross both last requests and original first cue on every set. Keep first-answer top two and letter logits. Require all prior exclusion sets, original 64-token grid, 17-row rotation, original down, gate and up tensors and exact recovery of all stored states and scores.",
    "activation": "Exchange post-activation gate or up alone, then both, between paired lists at that input channel only. Compare to exchanging each at the same control index. Replacing both must reproduce the other input scalar exactly. No recipient answer or group classifier enters the intervention.",
    "statistics": "For each last request require the following J endpoint decreases positive and above control: correct lead over all rivals and J minus K. Require greater requested lead loss on J than K, before and after control. Require greater J minus K decrease than on the first cue for the J list, raw and controlled. For exchange, require positive J lead loss and J minus K decrease, and both greater than control. Compare gate against up for both measures in both directions, and after matching. Report any failure. Use native thresholds of 380 for both endings. 96 stems per panel, each of four block means and both independent 1.2M stratified lower bounds >0 at .025/256. Require both panels separately. No averaging over instructions to rescue a failure.",
    "strict": "Test actual correctness loss with exact one-sided paired sign comparisons clean vs cut, matched vs cut and J vs K harm among jointly clean-correct pairs in each panel and last frame. Require all three p < .025/256 to claim a replicated strict answer effect for that frame. Ties are not wins. 28 continuous and 3 discrete comparisons x 4 groups = 124. One experiment, no refitting.",
}


def history():
    seen, used = p.history()
    for group in p.panels():
        for quartet in group:
            seen.add(frozenset(quartet[0][:4]))
            used.update(map(frozenset, quartet))
    check((len(seen), len(used)) == (13461, 21952), "history")
    return seen, used


@lru_cache(maxsize=1)
def pairs():
    seen, used = history()
    pool = [
        s
        for s in itertools.combinations(p.task.ABC, 4)
        if set(s).isdisjoint("JK")
        and frozenset(s) not in seen
        and all(frozenset((*s, c)) not in used for c in "JK")
    ]
    check(len(pool) == 253, "eligible stems")
    rng = random.Random(SEED)
    rows = []
    for s in rng.sample(pool, 192):
        stem = "".join(rng.sample(s, 4))
        rows.append([stem + c for c in rng.sample("JK", 2)])
    return rows


def layout(job):
    check(job in (0, 1, 2), "worker")
    return [
        {
            "panel": label,
            "frame": frame,
            "words": [w for q in pairs()[i * 96 + job : (i + 1) * 96 : 3] for w in q],
        }
        for i, label in enumerate("AB")
        for frame in FRAMES
    ]


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(pairs()),
        "index": p.spec()["index"],
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
