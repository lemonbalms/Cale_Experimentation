"""Five-letter transfer and a within-batch test of expert inputs versus routing."""

import hashlib
import itertools
import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_carry as old
from experiments.cale.causal_stats import check

ROOT, LAYERS = old.ROOT, old.LAYERS
GROUPS = {1: ("354", "355"), 2: ("356", "357"), 3: ("358", "359")}
SEED, FAMILY = 281761, 512
ENDS = ("ABCD", "JKLM", "QRST", "WXYZ")
PATHS = ("fixed", "route", "input", "both", "live")
ARMS = (
    "clean",
    *(k + "." + label for k in ("target", "control") for label in PATHS[:4]),
    "target.live",
    "control.live",
    "target.repaired",
    "control.repaired",
    "cut",
    "checkpoint",
    "undo",
)
I = {k: i for i, k in enumerate(ARMS)}
HEADS = old.HEADS
ORDER = old.q.ORDER


def groups():
    used, _ = old.history()
    for panel in old.PLAN["panels"]:
        for quartet in panel:
            used.update(map(frozenset, quartet))
    check(len(used) == 11224, "history")
    rng = random.Random(SEED)
    seen = set()
    panels = [[], [], []]
    for ends in ENDS:
        options = [
            x
            for x in itertools.combinations(old.q.ABC, 4)
            if frozenset(x) not in used and set(x).isdisjoint(ends)
        ]
        rng.shuffle(options)
        for panel, size in zip(panels, (8, 24, 24), strict=True):
            for _ in range(size):
                while True:
                    t = options.pop()
                    sets = {frozenset((*t, c)) for c in ends}
                    if frozenset(t) not in used and seen.isdisjoint(sets):
                        break
                stem = "".join(rng.sample(t, 4))
                panel.append([stem + c for c in rng.sample(ends, 4)])
                seen.update(sets)
                used.add(frozenset(t))
    check(len(seen) == 896 and len(used) == 11448, "overlap")
    return panels


PLAN = {
    "previous": "1a1b706862ac242ce91b4aaff75db50f1961623861a5b0716b7f6b88f6f7c341",
    "seed": SEED,
    "family": FAMILY,
    "groups": GROUPS,
    "heads": HEADS,
    "layers": LAYERS,
    "arms": ARMS,
    "panels": groups(),
    "sentinels": old.PLAN["sentinels"],
    "template": old.PLAN["template"],
    "ends": ENDS,
    "question": "Does the amplification of a mixed letter persist for five letters, and is it mediated by the input to routed experts or by top-eight choices and weights?",
    "eligibility": "Reserve 32 distinct quartets for a separate unmodified pilot. Require at least 112/128 unique wins and positive mean gap per ending family. No resampling, training or adaptive exclusion. For each fixed confirmation cohort require natural and clean last-letter gates for all recipient slots, all three shifts. No pooling.",
    "design": "The two confirmation cohorts contain 96 unseen stems each in four ending strata. In three runs rotate donors by +1,+2,+3 and repeat all roles on the same stems. Use each prefix as one unit. Mix 50% of the donor state at the last row of layer 34 for either 18+19 or 28+29. Require both pairs and their four factorial states in each 64-row batch. Restore the checkpoint columns and undo the midpoint. Hold all later attention writes at recipient baseline.",
    "mechanism": "At 34 through 39 independently clamp the final token input to the routed experts, and the eight indices together with their weights. In the four factorial states hold the shared expert including sigmoid and all four injection gains clean. In live let those paths respond too. In repaired overwrite both inputs with clean values then reinsert live inputs. Verify exact recovery at each layer, the clean routed output for the double clamp, and reconstruction of every actual residual addition.",
    "score": "Contrast chosen rival vs the other two, subtracting that batch's clean contrast for the same recipient. Sum 12 choices in units of 1/24. Repeat on strict vocabulary wins. Test transfer for fixed, both and live, and both signs of routing with/without input, input with/without routing, input minus routing, interaction, both minus fixed, live minus fixed and live minus both. Always test raw and matched differences. Do not infer a zero effect from a failed test.",
    "decision": "Require a positive full live transfer and a positive live-minus-fixed for amplification. Require positive both-minus-fixed for attributing amplification to the routed block. Require both backgrounds for each component and a direct difference for dominance. Each test needs all four stratum means positive and one-sided lower bounds above zero at .025/512 for target and target minus control. Use two 1.2M stratified draws for margins and exact discrete tails for wins. Repeat independently in A and B. Keep cross-shift drift and individual failures.",
}


def inputs(tok, *, plan=PLAN):
    sentinel = [w for pair in plan["sentinels"] for w in pair]
    seq, meta = ORDER.prepare(tok, sentinel, plan["template"])
    check(meta["length"] == 61 and meta["start"] == 43 and meta["cue"] == -20, "legacy")
    for panel in plan["panels"]:
        for words in panel:
            for w in words:
                pair = ORDER.prior.task.encode(tok, w, (plan["template"],))
                for i, r in enumerate(pair):
                    ref = seq[sentinel[0]][i].copy()
                    ref[43:53] = [x for c in w for x in (ord(c) - 33, *ref[44:46])][:-2]
                    check(len(r) == 64 and r == ref, "five-letter alignment")
                seq[w] = [pair[1]]
    check(len(seq) == 1024, "distinct sequences")
    meta.update(trial_length=64, last_letter=55, trial_digest=lab_plan.digest(seq))
    return seq, {"plan": lab_plan.digest(plan), "meta": meta}


def frozen():
    check(
        hashlib.sha256((ROOT / "pivot-carry.json").read_bytes()).hexdigest()
        == PLAN["previous"],
        "previous",
    )
    m = preflight.read(ROOT / "pivot-dispatch-inputs.json")
    check(m["plan"] == lab_plan.digest(PLAN), "plan")
    return m


class Study:
    ARMS, I, LAYERS, PAIRS = ARMS, I, LAYERS, old.Study.PAIRS
    frozen = staticmethod(frozen)
    inputs = staticmethod(inputs)

    def __init__(self, shift):
        self.shift = shift
        self.GROUPS = GROUPS[shift]

    def samples(self):
        return [PLAN["sentinels"], *PLAN["panels"][1:]]

    def metadata(self, job):
        check(job in range(3), "job")
        return {
            "job": job,
            "shift": self.shift,
            "plan": lab_plan.digest(PLAN),
            "input": lab_plan.digest(frozen()),
            "pairs": [g[job::3] for g in PLAN["panels"][1:]],
            "arms": list(ARMS),
        }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = inputs(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2))
