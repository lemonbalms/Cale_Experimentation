"""350–353. Which downstream updates are necessary for quartet identity transfer?"""

import hashlib
import itertools
import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_quartet as q
from experiments.cale.causal_stats import check

ROOT, LAYERS = q.ROOT, q.LAYERS
GROUPS = {"target": ("350", "351"), "control": ("352", "353")}
HEADS = {"target": [18, 19], "control": [28, 29]}
PATHS = ("full", "carry", "moe", "attention")
ARMS = (
    "clean",
    *(k + str(j) for k in PATHS for j in (1, 2, 3)),
    "repair",
    "cut",
    "undo",
)
I = {k: i for i, k in enumerate(ARMS)}
SEED, FAMILY = 281753, 512


def history():
    old, seen = q.history()
    for panel in q.PLAN["panels"]:
        for four in panel:
            old.update(map(frozenset, four))
            seen.add(frozenset(four[0][:3]))
    check((len(old), len(seen)) == (10456, 1760), "history")
    return old, seen


def groups():
    old, seen = history()
    candidates = [
        t
        for t in itertools.combinations(q.ABC[:22], 3)
        if frozenset(t) not in seen
        and all(frozenset((*t, v)) not in old for v in "WXYZ")
    ]
    check(len(candidates) == 209, "reservoir")
    rng = random.Random(SEED)
    stems = sorted("".join(rng.sample(t, 3)) for t in rng.sample(candidates, 192))
    panels = [[[stem + c for c in "WXYZ"] for stem in stems[j::2]] for j in (0, 1)]
    for group in panels:
        for words in group:
            old.update(map(frozenset, words))
            seen.add(frozenset(words[0][:3]))
    check((len(old), len(seen)) == (11224, 1952), "overlap")
    return panels


PLAN = {
    "previous": "5995265935c113908fc82a82c126eabbcf79d85de334854408cb3866b1d236c3",
    "groups": GROUPS,
    "heads": HEADS,
    "layers": LAYERS,
    "arms": ARMS,
    "seed": SEED,
    "family": FAMILY,
    "panels": groups(),
    "sentinels": q.PLAN["sentinels"],
    "template": q.PLAN["template"],
    "input": "Only last cue. Of 209 available unseen prefix sets shared by W,X,Y,Z randomly take 192, shuffle their three letters, alphabetize by presented prefix and assign alternately to A and B, 24 per quartile per cohort. 768 distinct word sets. Same recipients and batch order in 18+19 vs 28+29. No selection by score. Earlier sentinel inputs only for execution checks.",
    "question": "Does the preference for the rival used to construct the pair midpoint propagate along the additive residual, or require new downstream updates? Is it amplified or suppressed by the downstream attention and mixture-of-experts writes?",
    "intervention": "Repeat with-j from 346 on each quartet for j=1,2,3. Retain the actual attention write at 34 including its hyperconnection gains. From the 34 MLP through the last 39 MLP clamp no writes, both types of writes, attention writes only, or MLP writes only to the corresponding clean recipient at the last row. Each write includes its four actual gain factors. Use the clamped attention result as input to the subsequent MLP. Accumulate in native precision. The final hyperconnection mixer stays active. Require exact reconstruction of every unpatched addition, unchanged earlier rows, identical post-34 seeds for each donor across paths, checkpoint repair of the first exchange, cancellation by substituting the original projection, and undo of the input edit. Replay all three to final state and strict scores.",
    "identity": "Within each prefix score the included rival's logit minus mean of the remaining two rivals averaged over all 12 cyclic choices. The same contrast using strictly unique vocabulary wins uses integer sums in units of 1/24. Report each receiver separately. Prefix is the independent unit. For each path require both positive target and target above the matched control. Replication requires both cohorts and all four prefix strata, clean and separate natural baselines in each layout. Do not pool.",
    "tests": "Prespecify full and carry transfer, carry more than half full, carry more than full and full more than carry. Test both signs of adding MoE writes with attention frozen and with attention active, and vice versa. Test both interaction signs. Every directional claim needs both the target effect and the direct target-minus-control contrast. Report full vs carry even if effects are unequal across the two backgrounds. Require full transfer for path claims, carry positive and over half for a majority. All projection seeds nonzero, exact checkpoint and hidden-state restoration. Same .025/512 threshold, positive four stratum means, two 1.2M stratified resamples for logits and exact discrete resampling. Treat score and strict-answer claims independently.",
}


def inputs(tok):
    words = [w for pair in PLAN["sentinels"] for w in pair] + [
        w for panel in PLAN["panels"] for words in panel for w in words
    ]
    seq, meta = q.ORDER.prepare(tok, words, PLAN["template"])
    check(len(seq) == 896 and meta["length"] == 61 and meta["cue"] == -20, "layout")
    for panel in PLAN["panels"]:
        for words in panel:
            for a, b in itertools.combinations(words, 2):
                check(
                    [i for i in range(61) if seq[a][1][i] != seq[b][1][i]] == [52],
                    "alignment",
                )
    return seq, {"plan": lab_plan.digest(PLAN), "meta": meta}


def frozen():
    check(
        hashlib.sha256((ROOT / "pivot-quartet.json").read_bytes()).hexdigest()
        == PLAN["previous"],
        "previous",
    )
    m = preflight.read(ROOT / "pivot-carry-inputs.json")
    check(m["plan"] == lab_plan.digest(PLAN), "plan")
    return m


class Study:
    ARMS, I, LAYERS, PAIRS = ARMS, I, LAYERS, q.prior.PAIRS
    frozen = staticmethod(frozen)

    def __init__(self, name):
        self.name = name
        self.GROUPS = GROUPS[name]

    def samples(self):
        return [PLAN["sentinels"], *PLAN["panels"]]

    def inputs(self, tok):
        seq, meta = inputs(tok)
        for panel in PLAN["panels"]:
            for words in panel:
                for w in words:
                    seq[w] = [seq[w][1]]
        return seq, meta

    def metadata(self, job):
        check(job in range(3), "job")
        return {
            "job": job,
            "block": self.name,
            "plan": lab_plan.digest(PLAN),
            "input": lab_plan.digest(frozen()),
            "pairs": [g[job::3] for g in PLAN["panels"]],
            "arms": list(ARMS),
        }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = inputs(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2))
