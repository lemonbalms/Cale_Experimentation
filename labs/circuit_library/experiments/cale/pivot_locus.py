"""326/327. Cross-context mean writes at layer 34, its complement and their union."""

import hashlib
import itertools
import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_axis as prior
from experiments.cale.causal_stats import check

ROOT = prior.ROOT
LAYERS = prior.LAYERS
GROUPS = ("326", "327")
SEEDS = (281581, 281591)
PAIRS = prior.PAIRS
SITES = {"all": LAYERS, "focus": (34,), "rest": tuple(x for x in LAYERS if x != 34)}
COMP = {"focus": "rest", "rest": "focus"}
CONTROL = ("rotate", "other")
ARMS = (
    "clean",
    *SITES,
    *(k + "." + c for k in (*SITES, "add_focus", "add_rest") for c in CONTROL),
    "self",
    "undo",
)
I = {k: i for i, k in enumerate(ARMS)}
FAMILY = 512


def samples():
    old = prior.samples()
    seen = {frozenset(x[0][:3]) for panel in old for x in panel}
    letters = sorted(set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") - set("".join(PAIRS)))
    pool = [
        t
        for t in itertools.combinations(letters, 3)
        if t[-1] >= "W" and frozenset(t) not in seen
    ]
    check(len(pool) == 196, "available prefixes")
    result = [old[0]]
    for seed in SEEDS:
        rng = random.Random(seed)
        rng.shuffle(pool)
        panel = []
        for pair in PAIRS:
            for _ in range(24):
                prefix = "".join(rng.sample(pool.pop(), 3))
                panel.append([prefix + c for c in pair])
        result.append(panel)
    return result


def conditions(layer):
    check(layer in LAYERS, "layer")
    active = "focus" if layer == 34 else "rest"
    complement = COMP[active]
    # Rows for 'add' perform an ordinary write outside the tested subset.
    pairs = [(k, k) for k in ("all", active)] + [("add_" + active, "all")]
    edit = ["all", active, *("add_" + complement + "." + k for k in CONTROL)]
    return edit, pairs


PLAN = {
    "parent": lab_plan.digest(prior.PLAN),
    "report": "66e6cc56d3c26971aef08740caccb42e000121c182969a5f9d00a77c436b9f7c",
    "samples": samples(),
    "arms": ARMS,
    "sites": SITES,
    "seeds": SEEDS,
    "family": FAMILY,
    "groups": GROUPS,
    "selection": "324/325 preset showed recipient loss and paired-letter gain, but both cohorts failed control geometry. Select 34 from its largest last-cue signed separation. This is a new experiment. Keep all six calibration means byte-identical. New contexts per contrast, also allowing A. Neither tests nor controls change the tolerance on any example.",
    "intervention": "Preset only, never read the other test letter's activations. Write the paired calibration mean on the measured axis of w, the -3 lag contribution to -2 V. The opposite identity follows from the known current label and a fixed contrast. Apply at 34 alone, all except 34, or all six. Compare each to a matched rotated and an unrelated contrast axis. Also ask if adding either subset to the other subset matters, comparing the union to controls in which that subset alone is perturbed along unrelated directions. Self sets the same label's mean. Undo overwrites a mean edit from a separately reloaded filter.",
    "geometry": "Measure differences after BF16 rounding per recipient and cue. Each direct control matches its treatment's realized length. Conditional controls match the union's length at each tested site. Use the first valid match in order: unchanged axis, then restrict to coordinates where |origin| <= 0.12, 0.06, 0.03 times the requested length, reorthogonalize there and rematch. No access to answer scores. Retain original failures and final geometry, intended alignment, primary axial projection, layer and subset. Require original 324 limits and realized primary movement in the prescribed direction with cosine >=.8 for doses >=.02 of origin length. No excluded items.",
    "tests": "Both clean layouts and every role/cue must pass original gates. For each recipient role and site set require last-cue native loss and other-letter gain by wins and strongest-competitor margin vs both baselines, self, and per-item stronger direct control. Also compare donor gain over clean on last vs first cues. For each added subset require both metrics of both effects over the complementary subset and stronger conditional control. Test both roles in each cohort separately, positive in each 24-prefix stratum and one-sided .025/512 lower bounds as in 324. No equivalence from a null. Evaluate cue specificity and conditional necessity separately from sufficiency. Show per-item switches in both directions. The prior rank-one probe alone does not establish causal use.",
}


def inputs(tok):
    seq, meta = prior.ORDER.prepare(
        tok, [w for group in samples() for pair in group for w in pair], prior.TEMPLATE
    )
    check(len(seq) == 512 and meta["length"] == 61 and meta["cue"] == -20, "input")
    for group in samples():
        for a, b in group:
            for u, v in zip(seq[a], seq[b], strict=True):
                check([i for i in range(61) if u[i] != v[i]] == [52], "token mismatch")
    return seq, {"plan": lab_plan.digest(PLAN), "meta": meta}


def frozen():
    check(
        hashlib.sha256((ROOT / "pivot-axis.json").read_bytes()).hexdigest()
        == PLAN["report"],
        "prior study",
    )
    meta = preflight.read(ROOT / "pivot-locus-inputs.json")
    check(meta["plan"] == lab_plan.digest(PLAN), "locus plan")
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
