"""274/275. Evaluate a frozen head set and the three-switch truth table on new lists."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_headscan as scan
from experiments.cale.causal_stats import check

ROOT = scan.ROOT
p = scan.previous
GROUPS = ("274", "275")
SEEDS = (280681, 280687)
NAMES = ("full", "selected", "matched", "random", "rest", "linear", "attention")
ARMS = (
    p.ARMS[:8]
    + tuple(f"{tag}.{op}" for tag in NAMES for op in ("add", "cut"))
    + (
        "seps",
        "except",
        "plus",
        "minus",
        "001",
        "010",
        "011",
        "rebuild",
        "output.add",
        "output.cut",
    )
)
I = {tag: j for j, tag in enumerate(ARMS)}
CELLS = ("clean", "001", "010", "011", "post19", "full.add", "full.cut", "post27")
REPLAYS = (
    ("undo", "clean"),
    ("rebuild", "post27"),
    ("output.add", "full.add"),
    ("output.cut", "full.cut"),
)
PRECEDING = p.f.existing() + p.f.panels() + p.panels()


def panels():
    return p.f.generate(SEEDS, PRECEDING)


def selection(result):
    check(result["plan"] == lab_plan.digest(scan.PLAN), "screen identity")
    fixed = result["selection"]
    check(set(fixed) == {str(i) for i in scan.LAYERS}, "screen layers")
    for i, n in scan.HEADS.items():
        v = fixed[str(i)]
        check(
            set(v) == {"selected", "matched", "random"}
            and all(len(z) == 2 for z in v.values()),
            "group width",
        )
        unique = {h for z in v.values() for h in z}
        check(
            len(unique) == 6 and all(type(h) is int and 0 <= h < n for h in unique),
            "distinct heads",
        )
    return fixed


def heads(fixed, i, key):
    layer = fixed[str(i)]
    if key in layer:
        return tuple(layer[key])
    if key == "full":
        return tuple(range(scan.HEADS[i]))
    if key == "rest":
        return tuple(k for k in range(scan.HEADS[i]) if k not in layer["selected"])
    check(key in ("linear", "attention"), "group name")
    return (
        tuple(layer["selected"]) if (key == "linear") == (i in p.f.edge.LINEAR) else ()
    )


def joint(x, t):
    y = np.stack([x[name]["other"][:, t] for name in CELLS], 1)
    return (
        (y == np.array([0, 0, 0, 0, 0, 1, 0, 1])).all(1)
        & (x["clean"]["native"][:, t] == 1)
    ).astype(int)


def terms(data):
    result = {}
    for label, x in data.items():
        y = joint(x, 1)
        result[label + ".joint.rate"] = (y, 0.5)
        result[label + ".joint.direction"] = (y - joint(x, 0), 0)
        for m, k in p.METRICS.items():
            for t in (0, 1):

                def v(tag, x=x, k=k, t=t):
                    return x[tag][k][:, t]

                def put(name, z, absolute=False, label=label, m=m, t=t):
                    result[f"{label}.{name}.{t}.{m}"] = (
                        z,
                        0.5 if absolute and m == "wins" else 0,
                    )

                floor = np.minimum(v("prefix"), v("post27"))
                put("base.abs", floor, True)
                put(
                    "base.control",
                    floor - np.maximum.reduce([v("clean"), v("rot+"), v("rot-")]),
                )
                put("base.later", v("post27") - v("post19"))
                put("selected.abs", v("selected.add"), True)
                put(
                    "selected.add",
                    v("selected.add")
                    - np.maximum.reduce(
                        [v("post19"), v("matched.add"), v("random.add")]
                    ),
                )
                put(
                    "selected.cut",
                    np.minimum.reduce([v("post27"), v("matched.cut"), v("random.cut")])
                    - v("selected.cut"),
                )
                if t == 0:
                    continue
                put("tail.abs", v("full.add"), True)
                put(
                    "tail.control",
                    v("full.add")
                    - np.maximum.reduce(
                        [v("post19"), v("seps"), v("plus"), v("minus")]
                    ),
                )
                put("tail.remove", v("post27") - v("full.cut"))
                put("tail.specific", v("except") - v("full.cut"))
                put("early.without_list", v("full.add") - v("001"))
                put("early.with_list", v("post27") - v("011"))
                put("majority.add", 2 * v("selected.add") - v("post19") - v("full.add"))
                put("majority.cut", v("post27") + v("full.cut") - 2 * v("selected.cut"))
                for key in ("linear", "attention", "rest"):
                    put(f"over_{key}.add", v("selected.add") - v(key + ".add"))
                    put(f"over_{key}.cut", v(key + ".cut") - v("selected.cut"))
                put("type.add", v("linear.add") - v("attention.add"))
                put("type.cut", v("attention.cut") - v("linear.cut"))
                put(
                    "direction.delta",
                    v("post27")
                    - v("full.cut")
                    - x["post27"][k][:, 0]
                    + x["full.cut"][k][:, 0],
                )
    check(len(result) == 120, "family")
    return result


PLAN = {
    "parent": lab_plan.digest(scan.PLAN),
    "samples": panels(),
    "seeds": SEEDS,
    "groups": GROUPS,
    "arms": ARMS,
    "cells": CELLS,
    "replays": REPLAYS,
    "hypothesis": "Early transfer E and late trailing reads T jointly control right-to-left endpoint choices with and without late list reads D. The two best heads per layer under the 273 rule may account for this switch. Confirm on two fresh panels with both Korean prompts on every item.",
    "intervention": "Keep the ordinary prefix or inject its exchanged trajectory after layer 15. For every main head contrast the changed post-list states persist at 19. From 20 to 27 inject the opposite pre-list read into the selected head columns before projecting at the seven tail positions only, or remove that read in the active background. Compare both full-head operations to independent projection-output patches and to full 111 reconstruction. Restore the pre-list part at 27. Keep delimiter and two rotation controls. 001,010,011 start from the original through 19.",
    "selection": "Freeze the full digest of the 273 report in shard metadata. The plan fixes selection and disjoint same-layer controls via its parent. Test only selected, matched, random, the 208 remaining heads, the selected linear heads, and the selected full attention heads. No retuning.",
    "base": "Require both native sides of each template to pass original criteria. Require the per-item minimum of prefix and 111 above absolute and above the strongest clean or rotation and require 111 over 100. For T on right-to-left repeat the four 271 tests. Test E with 101 over 001 and 111 over 011. Require both directions of the base for the direction contrast. Joint needs T and E and both base directions. Count only original-correct cases satisfying 00000101 in binary EDT order among all 96. Require >0.5 and above opposite direction. No prior study counts as confirmation.",
    "claims": "Right-to-left is primary. Conditional on T and E, report selected.add absolute, over per-item best of matched, random or post19, and selected.cut below per-item minimum of matched, random or post27. Require all three for a selective sufficient group. Separately report both contrasts together independent of absolute. Majority requires selective sufficiency and over half of the full effect in both operations. Secondary comparisons against linear subset, attention subset, rest and linear over attention each require both operations and prior selection contrasts. Reverse direction is a specificity check with its own base gate only.",
    "statistics": "120 tests per panel. Both directions retain all strict first-step winners and strongest-rival margins. Four blocks of 24 each above threshold, discrete exact and both continuous bootstrap lower bounds above threshold, same 0.025/256 family allowance. Absolute >0.5 wins, gap >0. Contrasts >0. Claims require both panels. Report each wording separately. Never infer parameter storage from route manipulations.",
}


def prepare(tok):
    seqs = []
    descriptions = []
    for words in panels():
        pairs, meta = p.f.prepare_for(tok, PLAN, (words, words))
        seqs.extend(pairs)
        descriptions.extend(meta["meta"])
    return seqs, {"plan": lab_plan.digest(PLAN), "meta": descriptions}


def inputs():
    obj = p.f.inputs_for("subset", PLAN, [g for g in panels() for _ in p.PROMPTS])
    check(len(obj["meta"]) == 4, "manifest")
    return obj


def metadata(job, result):
    selection(result)
    return {
        "job": job,
        "plan": lab_plan.digest(PLAN),
        "definition": lab_plan.digest(result),
        "inputs": lab_plan.digest(inputs()),
        "words": [w for g in panels() for _ in p.PROMPTS for w in g[job::3]],
    }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = prepare(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2))
