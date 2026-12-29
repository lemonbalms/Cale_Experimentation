"""276/277. Frozen layer-24 column intervention and norm-preserving message controls."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_projection as bank
from experiments.cale.causal_stats import check

prev = bank.subset
ROOT = prev.ROOT
timing = prev.p
GROUPS = ("276", "277")
SEEDS = (280699, 280703)
BACKGROUND = ("clean", "post19", "post27")
WEIGHTS = ("zero", "restore", "plus", "minus", "near", "random")
MESSAGES = ("signal", "clockwise", "counter")
ARMS = (
    timing.ARMS[:8]
    + tuple(f"{base}.{op}" for base in BACKGROUND for op in WEIGHTS)
    + tuple(f"{mode}.{op}" for mode in ("add", "cut") for op in MESSAGES)
)
I = {tag: j for j, tag in enumerate(ARMS)}
REPLAYS = (("undo", "clean"), *((f"{base}.restore", base) for base in BACKGROUND))
TARGET = 3
CONTROLS = (2, 11)
START = 384
END = 512


def panels():
    return timing.f.generate(SEEDS, prev.PRECEDING + prev.panels())


def projection():
    z = preflight.read(ROOT / "pivot-projection.json")
    check(
        z["projection"] == bank.KEY
        and z["revision"] == preflight.REVISION
        and z["shape"] == list(bank.SHAPE)
        and z["layer24"] == {"selected": [3, 15], "matched": [2, 8], "random": [11, 5]},
        "projection",
    )
    return z


def terms(data):
    tests = {}
    for key, x in data.items():
        for m, k in timing.METRICS.items():
            for t in (0, 1):

                def v(tag, t=t, x=x, k=k):
                    return x[tag][k][:, t]

                def put(name, row, absolute=False, key=key, m=m, t=t):
                    tests[f"{key}.{name}.{t}.{m}"] = (
                        row,
                        0.5 if absolute and m == "wins" else 0,
                    )

                origin = np.minimum(v("prefix"), v("post27"))
                put("base.abs", origin, True)
                put(
                    "base.controls",
                    origin - np.maximum.reduce([v("clean"), v("rot+"), v("rot-")]),
                )
                put("base.later", v("post27") - v("post19"))
                put("add.abs", v("add.signal"), True)
                put("add.effect", v("add.signal") - v("post19"))
                put(
                    "add.angle",
                    v("add.signal") - np.maximum(v("add.clockwise"), v("add.counter")),
                )
                put("cut.effect", v("post27") - v("cut.signal"))
                put(
                    "cut.angle",
                    np.minimum(v("cut.clockwise"), v("cut.counter")) - v("cut.signal"),
                )
                for label, b in (("active", "post27"), ("early", "post19")):
                    put(label + ".drop", v(b) - v(b + ".zero"))
                    put(
                        label + ".control",
                        np.minimum(v(b + ".near"), v(b + ".random")) - v(b + ".zero"),
                    )
                field = "native" if m == "wins" else "gap"
                native = x["clean"][field][:, t] - x["clean.zero"][field][:, t]
                put("native.drop", native)
                put(
                    "native.control",
                    np.minimum(
                        x["clean.near"][field][:, t], x["clean.random"][field][:, t]
                    )
                    - x["clean.zero"][field][:, t],
                )
                put("active.specific", v("post27") - v("post27.zero") - native)
                put(
                    "active.angle",
                    v("post27") - np.maximum(v("post27.plus"), v("post27.minus")),
                )
    check(len(tests) == 128, "family")
    return tests


PLAN = {
    "parent": lab_plan.digest(prev.scan.PLAN),
    "projection": lab_plan.digest(projection()),
    "groups": GROUPS,
    "seeds": SEEDS,
    "samples": panels(),
    "arms": ARMS,
    "replays": REPLAYS,
    "target": TARGET,
    "controls": CONTROLS,
    "scope": "Use highest-ranked head from screen 273 regardless of subset study outcomes. Two fresh disjoint 96-list cohorts with both prompts, full vocabulary, both directions. No correct-only filtering. H3 column interval [384,512) of layer 24 linear output projection. Confirming message and parameter interventions separately.",
    "weights": "At every position on clean, post19, post27 replace one projection by a zeroed H3 block, its exact reload from independent private storage, either signed output-plane quarter-turn of the H3 block, or deletion of H2 or H11. Require exact recovery in the same batch after every subsequent layer. Native score is original endpoint. Other arms score the opposite endpoint. Check loss versus each matched-size block using the worse per-item control and active excess loss over native. This tests dependence at this site, not storage of portable knowledge.",
    "message": "At layer 24 only rerun attention with the other pre-list input at eight positions. Take H3 preprojection delta in the seven tail positions only. Substitute in post19 or remove in post27. Compare to signed orthogonal rotations of that same projected output delta, holding the recipient output fixed elsewhere. Require the realized Frobenius norm ratio on each item within 3 percent and absolute cosine below 0.03 after BF16 rounding or withhold angle claims. Report any zero deltas. Whole-weight rotations preserve isolated head Gram; do not assume equal total network perturbations.",
    "criteria": "Use prior native gate per prompt. Base requires min of prefix and post27 absolute and over strongest per-item clean or rotated control plus post27 over post19. Every directional test requires wins and margin. Report add over baseline and both angles, absolute separately, cut over baseline and both angles. Only call bidirectional message evidence when add and cut pass. Weight dependence requires drop and control, active specificity adds excess over native and both weight angles. Never infer equivalence from nonsignificance. Both panels required per wording and direction.",
    "statistics": "128 tests per cohort, one sided .025/256 with fixed trio_stats resampling. Require corrected lower and all 24-list stratum means strictly above zero for effects and margins and above one half for absolute sole wins. Report all failures.",
}


def prepare(tok):
    seqs = []
    descriptions = []
    for words in panels():
        pairs, meta = timing.f.prepare_for(tok, PLAN, (words, words))
        seqs.extend(pairs)
        descriptions.extend(meta["meta"])
    return seqs, {"plan": lab_plan.digest(PLAN), "meta": descriptions}


def inputs():
    obj = timing.f.inputs_for(
        "block", PLAN, [g for g in panels() for _ in timing.PROMPTS]
    )
    check(len(obj["meta"]) == 4, "manifest")
    return obj


def metadata(job):
    return {
        "job": job,
        "plan": lab_plan.digest(PLAN),
        "inputs": lab_plan.digest(inputs()),
        "words": [w for g in panels() for _ in timing.PROMPTS for w in g[job::3]],
    }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = prepare(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2))
