"""306/307. Locate the post-filter writes from two adjacent input positions."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_rank as previous

p = previous.p
LINEAR = previous.ctl.LINEAR
GROUPS = ("306", "307")
SEEDS = (281197, 281207)
PAST = previous.PAST + previous.Study().panels()
ORIGINS = ("at3", "at4")
SITES = ((-3,), (-2,), (-4, -1))
MASKS = tuple(f"{n:03b}" for n in range(1, 8))
CELLS = tuple(o + "." + m for o in ORIGINS for m in MASKS)
REPAIRS = {o + ".undo" + str(k): (o + ".111", k) for o in ORIGINS for k in (0, 1)}
FIXED = {i: previous.ctl.ARMS[i] for i in (*range(6), 7, 8, 9, 11, 12, 13, 14)}
FAMILY = 640


def layout(extra):
    names = iter(extra)
    return tuple(FIXED[j] if j in FIXED else next(names) for j in range(32))


ARMS = layout((*CELLS, *REPAIRS, "zero"))
I = {tag: j for j, tag in enumerate(ARMS)}
REPLAYS = (
    ("undo", "clean"),
    ("zero", "first"),
    *((name, tag) for name, (tag, k) in REPAIRS.items()),
)


def plan():
    return {
        "key": "state",
        "parent": lab_plan.digest(previous.plan()),
        "groups": GROUPS,
        "samples": p.timing.f.generate(SEEDS, PAST),
        "seeds": SEEDS,
        "layers": LINEAR,
        "arms": ARMS,
        "replays": REPLAYS,
        "repairs": REPAIRS,
        "sites": SITES,
        "inputs": "Use the two wordings, directions, no padding and full replays. Retain original, post27, post19, early rotations, first-only and second-signal controls. All variable trajectories start at first-only after 24. Keep its non-final states for all later layers.",
        "route": "At six linear readers perturb prefilter V only using the concurrent paired-minus-first V at -3. At3 uses the actual paired V. At4 adds that same difference one token earlier. On each branch compare native and changed causal convolution with the same final query input. Three switches pass post-activation value differences at -3, -2 and the remaining endpoints (-4 and -1) respectively. Pass only final attention output. The -4 endpoint must stay equal for at3. 000 equals first. 111 must equal the full perturbation. No other projected channels may change.",
        "audit": "Require an unchanged reference and no nonfinal drift, actual prefilter dose within 3 percent, source displacement and rotation thresholds from the prior study. For each origin, block each inner destination on a copy of 111, then reassemble and rerun before committing any state. Require local damage at some layer for every case, exact replay of all subsequent states and first-step scores. Record postfilter V norms and cosine at both inner positions. These are descriptive, not matched doses.",
        "tests": "Two templates, two directions, wins and gaps. Per combination four source tests as in 302. Per origin test full over first, both interior writes over first and full over residual, plus add to none and removal from full for each of three bits. Test removal from the inner pair and addition to the residual for each of the two inner bits. Compare each inner bit alone against its rival and residual. 304 one-sided contrasts per panel, family 640, .025/640 per test, exact discrete and two 1.2M continuous bootstraps, four positive strata. No filtering.",
        "decision": "Gate native performance both ways and source replication before claims. Shared inner group needs both inner contrasts and full gain. Single inner write needs both addition and removal in both backgrounds of the other endpoints. Dominance further requires beating each rival alone. Report replication per origin, then their conjunction on both panels and wordings. Same destination does not imply same direction or a necessary natural route.",
    }


class Study(p.Study):
    ARMS = ARMS
    I = I

    def __init__(self):
        super().__init__("kind")
        self.PLAN = plan()
        self.key = self.PLAN["key"]
        self.GROUPS = GROUPS
        self.REPLAYS = REPLAYS
        self.FINAL_ONLY = ()
        self.steps = {i: 1 for i in LINEAR}
        self.HOOKS = 1 + len(self.steps)
        self.RECOVERY = 16


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = Study().prepare(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2, ensure_ascii=False))
