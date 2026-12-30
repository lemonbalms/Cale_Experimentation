"""Independent decomposition of the shared expert and four injection gains."""

import itertools
import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_dispatch as prev
from experiments.cale.causal_stats import check

ROOT, LAYERS = prev.ROOT, prev.LAYERS
SEED, FAMILY = 281771, 512
GROUPS = {j: (str(358 + 2 * j), str(359 + 2 * j)) for j in (1, 2, 3)}
PATHS = ("fixed", "routed", "gain", "shared", "live", "value")
ARMS = (
    "clean",
    *(k + "." + label for k in ("target", "control") for label in PATHS[:4]),
    "target.live",
    "control.live",
    "target.value",
    "control.value",
    "cut",
    "checkpoint",
    "undo",
)
I = {k: i for i, k in enumerate(ARMS)}


def groups():
    used, _ = prev.old.history()
    for panel in prev.old.PLAN["panels"]:
        for four in panel:
            used.update(map(frozenset, four))
    seen = set()
    for panel in prev.PLAN["panels"]:
        for four in panel:
            used.add(frozenset(four[0][:4]))
            seen.update(map(frozenset, four))
    check((len(used), len(seen)) == (11448, 896), "history")
    rng = random.Random(SEED)
    panels = [[], []]
    # Reserve the narrowest stratum first to avoid a greedy collision.
    for ends in reversed(prev.ENDS):
        options = [
            t
            for t in itertools.combinations(prev.old.q.ABC, 4)
            if frozenset(t) not in used
            and set(t).isdisjoint(ends)
            and all(frozenset((*t, c)) not in seen for c in ends)
        ]
        check(len(options) >= 48, "prefix reservoir")
        for i, t in enumerate(rng.sample(options, 48)):
            stem = "".join(rng.sample(t, 4))
            words = [stem + c for c in rng.sample(ends, 4)]
            panels[i % 2].append(words)
            used.add(frozenset(t))
            seen.update(map(frozenset, words))
    check((len(used), len(seen)) == (11640, 1664), "overlap")
    return [prev.PLAN["panels"][0], *panels]


PLAN = {
    "prior_plan": prev.frozen()["plan"],
    "panels": groups(),
    "seed": SEED,
    "family": FAMILY,
    "template": prev.PLAN["template"],
    "sentinels": prev.PLAN["sentinels"],
    "arms": ARMS,
    "layers": LAYERS,
    "groups": GROUPS,
    "heads": prev.HEADS,
    "origin": "Follow-up prompted by the first rotation of study 354. The five-letter pilot remains a reference and is not additional evidence. Two new 96-prefix cohorts in WXYZ, QRST, JKLM, ABCD strata, disjoint as unordered word sets and stem sets from the pilot and all preceding five-letter cohorts.",
    "design": prev.PLAN["design"],
    "mechanism": "At the last token, 34 through 39, fixed clamps all MLP outputs. Routed frees only routed computations. In the other arms routing remains adaptive. Gain frees four injection gains in addition, shared frees only the shared vector and its sigmoid in addition, live frees both. Value frees only the shared vector in addition to routing. Compare shared vs routed and live vs gain for the total shared path, gain vs routed and live vs shared for injection gains. Compare value vs routed and shared vs value for the sequential decomposition with gains fixed. All interventions within each batch with the same donor, recipient and matched control. Require exact restoration of checkpoint, cut and undo.",
    "score": "Same paired clean-subtracted 12-choice identity estimand, exact wins in units of 1/24, eligibility and error control as dispatch. Require live, fixed and live minus fixed positive. Test both signs of routed minus fixed, the four path contrasts, shared minus gain, interaction, value minus routed, shared minus value, the difference of these increments, and live minus routed. Each test must be positive in target and after matched subtraction with all stratum means positive and both 1.2M bootstrap bounds positive or the exact discrete bound positive at .025/512. Require both backgrounds for shared or gain attribution and a direct difference for dominance. Require both cohorts. A negative estimate of amplification is not an absence finding.",
}


def inputs(tok):
    return prev.inputs(tok, plan=PLAN)


def frozen():
    meta = preflight.read(ROOT / "pivot-injection-inputs.json")
    check(meta["plan"] == lab_plan.digest(PLAN), "injection plan")
    return meta


class Study:
    ARMS, I, LAYERS, PAIRS = ARMS, I, LAYERS, prev.Study.PAIRS
    inputs = staticmethod(inputs)
    frozen = staticmethod(frozen)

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
