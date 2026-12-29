"""278/279: two routes and a spatial rescue from an independent column file."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_block as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
timing = prev.timing
screen = prev.prev
GROUPS = ("278", "279")
SEEDS = (280723, 280733)
PREVIOUS = screen.PRECEDING + screen.panels() + prev.panels()
FIXED = screen.selection(preflight.read(ROOT / "pivot-headscan.json"))
check(FIXED["24"] == prev.projection()["layer24"], "leader")
ROUTES = ("h", "rest", "pair", "near", "random")
OPS = ("add", "cut")
EDITS = (
    "zero",
    "reload",
    "tail",
    "elsewhere",
    "move",
    "plus",
    "minus",
    "blank2",
    "blank11",
    "native",
    "zero.ref",
    "join",
)
ARMS = (
    timing.ARMS[:8]
    + tuple(f"{op}.{key}" for key in ROUTES for op in OPS)
    + EDITS
    + ("match.h", "match.rest")
)
I = {k: j for j, k in enumerate(ARMS)}
REPLAYS = (
    ("undo", "clean"),
    ("zero.ref", "zero"),
    ("reload", "add.h"),
    ("join", "add.h"),
)
LAYER = 24
TARGET = 3


def panels():
    return timing.f.generate(SEEDS, PREVIOUS)


def heads(tag, i):
    check(tag in ARMS[8:] and i in screen.scan.LAYERS, "route")
    if tag in EDITS:
        tag = "add.h" if tag != "zero.ref" else ""
    if not tag:
        return ()
    op, key = tag.split(".")
    cat = (
        "matched"
        if op == "match" or key == "near"
        else "random"
        if key == "random"
        else "selected"
    )
    group = tuple(FIXED[str(i)][cat])
    if key in ("h", "rest"):
        single = 2 if op == "match" else TARGET
        return tuple(k for k in group if ((i, k) == (LAYER, single)) == (key == "h"))
    return group


def cells(mode):
    if mode == "add":
        return ("post19", "add.h", "add.rest", "add.pair")
    check(mode == "cut", "mode")
    return ("cut.pair", "cut.rest", "cut.h", "post27")


def terms(data):
    out = {}
    for label, x in data.items():
        for t in range(2):
            for m, k in timing.METRICS.items():

                def v(tag, x=x, k=k, t=t):
                    return x[tag][k][:, t]

                def put(tag, z, absolute=False, label=label, m=m, t=t):
                    out[f"{label}.{tag}.{t}.{m}"] = (
                        z,
                        0.5 if absolute and m == "wins" else 0,
                    )

                def high(*tags, v=v):
                    return np.maximum.reduce([v(q) for q in tags])

                def low(*tags, v=v):
                    return np.minimum.reduce([v(q) for q in tags])

                floor = low("prefix", "post27")
                put("base.abs", floor, True)
                put("base.control", floor - high("clean", "rot+", "rot-"))
                put("base.later", v("post27") - v("post19"))
                put(
                    "pair.add", v("add.pair") - high("post19", "add.near", "add.random")
                )
                put("pair.cut", low("post27", "cut.near", "cut.random") - v("cut.pair"))
                for key in ("h", "rest"):
                    put("add." + key, v("add." + key) - high("post19", "match." + key))
                for op in OPS:
                    a, h, r, b = map(v, cells(op))
                    put(op + ".both", np.minimum(h, r) - a)
                    put(op + ".overlap", h + r - a - b)
                put("cut.h_only", v("cut.rest") - v("cut.pair"))
                put("cut.rest_only", v("cut.h") - v("cut.pair"))
                put("weight", low("add.h", "blank2", "blank11") - v("zero"))
                put("rescue", v("tail") - high("zero", "native", "elsewhere"))
                put("geometry", v("tail") - high("move", "plus", "minus"))
    check(len(out) == 128, "family")
    return out


PLAN = {
    "parent": lab_plan.digest(prev.PLAN),
    "selection": FIXED,
    "seeds": SEEDS,
    "groups": GROUPS,
    "samples": panels(),
    "arms": ARMS,
    "replays": REPLAYS,
    "sites": timing.SITES,
    "routes": {
        tag: {str(i): heads(tag, i) for i in screen.scan.LAYERS} for tag in ARMS[8:]
    },
    "design": "Both Korean wordings on every new list. All directions and original misses retained. Exchange eight pre-list sites after layer 15 and keep their effects through 19. From 20 through 27 switch the prefix read at seven tail outputs only for specified heads. Add from post19, cut from post27. H=24.3, rest=other 15 from 273. Match H to 24.2 and rest to the other 15 of the matched set. All selected vs matched and random. Interpret effects only within the same background.",
    "estimands": "Right-to-left primary. Require both directions native in each wording per prior gate. For each wording and direction require both anchors and later gain, pair.add and pair.cut, then H and rest individually versus 100 and size controls, and H-only and rest-only versus cut.pair. Shared gains require per-list min(H-only,rest-only) above neither on each background. Test diminishing marginal returns separately by H+R-neither-both on both backgrounds. Scores and sole wins must both pass. Describe same-list truth patterns without an absolute prevalence claim.",
    "rescue": "In add.h only, remove H columns at all positions at layer 24. Compare loss to deletion of 24.2 and 24.11 and to intact. Verify removal reproduces zeroing H on post19. Restore from archive in full, only at seven tail sites, or everywhere else. Require full, joined and untouched controls to agree. Compare tail rescue against the strongest of removal, elsewhere and unmodified post19 H tail in the same deleted output. Compare with the same displacement at seven list separators, and both signed 90 degree rotations at the tail. Require all three realized norm ratios within 3 percent, nonzero deltas and absolute cosine <0.03 after BF16. Nested verdict requires native/base, add.h over its match, selective weight loss, rescue and geometry. No claim of general necessity or storage.",
    "tests": "128 one-sided tests per panel. Require four blocks of 24 and corrected lower bounds strictly above threshold for both sole wins over all vocabulary and gap over strongest rival. Absolute uses >.5 for wins and >0 for gap. All effects >0. Use trio_stats .025/256, exact stratified integer and two 1.2M continuous bootstrap runs. Do not pool across wordings, panels, directions, backgrounds or operations.",
}


def prepare(tok):
    seqs = []
    records = []
    for w in panels():
        x, y = timing.f.prepare_for(tok, PLAN, (w, w))
        seqs.extend(x)
        records.extend(y["meta"])
    return seqs, {"plan": lab_plan.digest(PLAN), "meta": records}


def inputs():
    obj = timing.f.inputs_for(
        "branch", PLAN, [w for w in panels() for _ in timing.PROMPTS]
    )
    check(len(obj["meta"]) == 4, "metadata")
    return obj


def metadata(job):
    check(type(job) is int and 0 <= job < 3, "job")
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
