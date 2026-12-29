"""328–331. Match both directions in V and separate six causal routes to the final row."""

import hashlib
import itertools
import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path
from string import ascii_uppercase

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_locus as prior
from experiments.cale.causal_stats import check

ROOT = prior.ROOT
LAYERS = prior.LAYERS
PAIRS = ("BT", "DR", "GQ", "KU")
SEEDS = (281617, 281623, 281627, 281641, 281647)
TIMES = tuple(range(34, 40))
GROUPS = {"stride": ("328", "329"), "reread": ("330", "331")}
ARMS = {
    "stride": (
        "clean",
        "self",
        "mid",
        "preset",
        "half",
        "equal",
        "high",
        "equal.rotate",
        "equal.other",
        "high.rotate",
        "high.other",
        "rest",
        "add.rotate",
        "add.other",
        "focus",
        "undo",
    ),
    "reread": (
        "clean",
        "rest",
        "equal",
        *(f"only{j}" for j in TIMES),
        *(f"cut{j}" for j in TIMES),
        "undo",
    ),
}
FAMILY = 1024


def history():
    old = {frozenset(w) for g in prior.prior.PAST for w in g}
    seen = set()
    for batch in [*prior.prior.samples(), *prior.samples()[1:]]:
        for a, b in batch:
            seen.add(frozenset(a[:3]))
            old.update([frozenset(a), frozenset(b)])
    check(len(old) == 7448 and len(seen) == 448, "prior coverage")
    return old, seen


def panels():
    old, seen = history()
    out = []
    for i, seed in enumerate(SEEDS):
        rng = random.Random(seed)
        rows = []
        for pair in PAIRS:
            pool = [
                t
                for t in itertools.combinations(ascii_uppercase, 3)
                if not set(t) & set(pair)
                and frozenset(t) not in seen
                and not any(frozenset((*t, v)) in old for v in pair)
            ]
            for t in rng.sample(pool, 16 if i == 0 else 24):
                prefix = "".join(rng.sample(t, 3))
                rows.append([prefix + c for c in pair])
                seen.add(frozenset(t))
                old.update(frozenset((*t, v)) for v in pair)
        out.append(rows)
    check(len(old) == 8344 and len(seen) == 896, "reused prefix or list")
    return out


PLAN = {
    "report": "805b3d485cf14613d2e1b7b748f73aa6252466147a02226ea07f1f8dee27016e",
    "panels": panels(),
    "seeds": SEEDS,
    "pairs": PAIRS,
    "layers": LAYERS,
    "template": prior.prior.TEMPLATE,
    "times": TIMES,
    "groups": GROUPS,
    "arms": ARMS,
    "family": FAMILY,
    "question": "Why did T to B fail at the opposite absolute endpoint? Distinguish unequal movement, a stronger original preference, and unequal downstream response. Locate the incremental 34 effect on the final letter contrast conditional on writes at the other five layers.",
    "data": "Use one new calibration set, 16 unique prefixes per letter pair, last cue only. Test each arm on all rolls of two fresh 96-prefix panels per study. Each panel contains 24 new prefixes per pair. GQ and KU extend the earlier BT and DR contrasts. Require the previous native criteria in both layouts, roles and cues. Retain ties and all failures.",
    "stride": "All writes change postactivation V at -2. At every listed layer, self, mid and preset place the coordinate of w from 324 at the original mean, midpoint and opposite mean. Half, equal and high shift from the current value along the axis by 0.5, 1 or 1.5 times the fixed mean separation toward the other letter. High is a stress test. Labels and pair identity are supplied, never the other test run. Compare equal and high to realized length-matched rotation and orthogonalized other-pair controls, and the marginal addition of layer 34 at equal dose to similarly matched controls leaving the other five intact. Also run equal only at 34 or at the other five layers.",
    "geometry": "Use BF16 scalar matching on fixed shifts and the frozen 326 control procedure. Retain initial failures. Require 326 control tolerances, primary cosine >=.8 if dose >=.02 of the origin norm, and per-example six-layer combined projected lengths in both directions within 2% of the intended combined shift for equal and high. Require per-example positive signed projection in layer 34. Gate independently by dose. No post hoc removal of failed examples.",
    "reread": "Fresh panels. Repeat equal and rest. Causally separate the immediate final-row path at layer 34 and later reads of row -2 at layers 35,36,37,38,39. For each stage open just that stage or cut just that stage. At 34 choose full versus rest final layer output. At later stages choose only -2 from the full or rest trajectory before each layer. Preserve each hybrid final state. Earlier positions must be identical. Restore an actual one-stage cut from the open state and rerun the layer to verify exact recovery. Also require clean undo via the checkpoint filter, all hidden rows and stored final scores.",
    "tests": "Primary continuous outcome is paired absent minus input last-letter logit (both cues). For each direction require equal and high gain over clean, natural, self, midpoint, and the stronger per-item control. Test strict paired winner gain and original winner loss separately, also against these references. Require stronger last than first gains separately. Check the ordered dose increments from clean through half, equal and high. For layer 34 test its addition over rest and the stronger conditional control. Require reread equal over rest separately. Test each stage only minus rest and equal minus cut, each also against its paired distractor stage (34 vs 35, 36 vs 37, 38 vs 39 and reverses). Evaluate continuous gain and paired wins separately. A stage claim requires conditional 34 gain above both matched controls in both stride panels, and both addition and removal contrasts in each fresh reread panel and direction. No claim about unedited necessity. Report interactions descriptively, no causal inference from intermediate lens scores.",
    "asymmetry": "Within BT only, paired by prefix, decompose oriented final pair gap difference (B to T minus T to B) into initial difference and response difference, where response is equal minus clean. Test both signs for initial, response, final and win-rate differences, and for each stage-specific only and cut response difference. Repeat in both cohorts. Use exact stratified bootstrap tails on 24 paired prefixes per pair for integer wins, and two fixed 1.2M bootstraps for continuous values. Overall tests use the four 24-prefix strata with positive means in each. Adjust each one-sided tail to .025/1024 for the combined families. Require agreement across panels. Record first-token winners over the full vocabulary, logit shifts and equal-dose geometry. A null is not equivalence.",
}


def inputs(tok):
    seq, meta = prior.prior.ORDER.prepare(
        tok,
        [w for batch in PLAN["panels"] for pair in batch for w in pair],
        prior.prior.TEMPLATE,
    )
    check(len(seq) == 896 and meta["length"] == 61 and meta["cue"] == -20, "input")
    for batch in PLAN["panels"]:
        for a, b in batch:
            for u, v in zip(seq[a], seq[b], strict=True):
                check([i for i in range(61) if u[i] != v[i]] == [52], "token mismatch")
    return seq, {"plan": lab_plan.digest(PLAN), "meta": meta}


def frozen():
    check(
        hashlib.sha256((ROOT / "pivot-locus.json").read_bytes()).hexdigest()
        == PLAN["report"],
        "previous study",
    )
    meta = preflight.read(ROOT / "pivot-stride-inputs.json")
    check(meta["plan"] == lab_plan.digest(PLAN), "study plan")
    return meta


def reads(name, i):
    check(name in ARMS["reread"] and i in TIMES, "unknown route")
    return name in ("equal", f"only{i}") or (
        name.startswith("cut") and name != f"cut{i}"
    )


class Study:
    LAYERS = LAYERS
    PAIRS = PAIRS
    inputs = staticmethod(inputs)
    frozen = staticmethod(frozen)

    def __init__(self, key):
        self.key = key
        self.GROUPS = GROUPS[key]
        self.ARMS = ARMS[key]
        self.I = {k: i for i, k in enumerate(self.ARMS)}

    def samples(self):
        start = 1 if self.key == "stride" else 3
        return [PLAN["panels"][0], *PLAN["panels"][start : start + 2]]

    def metadata(self, job):
        check(job in range(3), "job")
        return {
            "job": job,
            "input": lab_plan.digest(frozen()),
            "plan": lab_plan.digest(PLAN),
            "pairs": [g[job::3] for g in self.samples()[1:]],
            "arms": list(self.ARMS),
        }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, m = inputs(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(m, indent=2))
