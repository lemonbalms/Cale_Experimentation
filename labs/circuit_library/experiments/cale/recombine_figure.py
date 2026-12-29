"""Build a self-contained view of complete, verified crossover partitions only."""

import argparse
import base64
import json

import numpy as np

from experiments.cale import lab_plan, match_data, preflight
from experiments.cale import recombine_data as d
from experiments.cale import recombine_joint as joint
from experiments.cale import recombine_plan as p
from experiments.cale import recombine_report as r
from experiments.cale.causal_stats import check

ARMS = (
    "base",
    "edit",
    "block",
    "keep",
    "other",
    "edit.n0",
    "edit.n1",
    "rescue",
    "revert",
)
LAYOUTS = ("live", "fixed")


def panel(seed):
    rows, _, _, pred = d.source(seed)
    trials, refs = {}, {}
    for mode in p.MODES:
        trials[mode], refs[mode] = d.half(seed, mode)
    values = np.stack(
        [
            trials[mode][
                "base" if arm == "base" else match_data.key(layout, arm)
            ].reshape(-1, 4)
            for layout in LAYOUTS
            for mode in p.MODES
            for arm in ARMS
        ],
        axis=1,
    )
    high = (values.astype("<f4").view("<u4") >> 16).astype("<u2")
    check(
        np.array_equal((high.astype("<u4") << 16).view("<f4"), values), "score packing"
    )
    gold = {
        k: np.asarray(pred[k]).reshape(48, 4, 8)
        for k in ("original", "swapped", "reversed", "cross")
    }
    masks = [
        joint.collect(r.partition(trials, l, gold["original"]), gold)[1]
        for l in LAYOUTS
    ]
    stages = np.logical_and.reduce(masks)
    return {
        "seed": seed,
        "trial_digest": lab_plan.digest(refs),
        "scores": base64.b64encode(high.tobytes()).decode("ascii"),
        "counts": joint.counts(stages, gold["original"]),
        "rows": [
            [v["id"], v["list"], v["letters"], v["options"], v["slot"], v["cue"]]
            for v in rows
        ],
    }


def build(n):
    check(1 <= n <= len(p.SEEDS), "panel count")
    check(
        preflight.read(p.ROOT / "recombine-joint-plan.json") == joint.PROTOCOL,
        "protocol",
    )
    check(preflight.read(p.ROOT / "recombine-native.json") == d.native(), "baseline")
    groups = {p.SEEDS[s].split("-")[1]: panel(s) for s in list(p.SEEDS)[:n]}
    data = {"groups": groups, "layouts": LAYOUTS, "modes": p.MODES, "arms": ARMS}
    template = (p.ROOT / "recombine_view.html.in").read_text()
    check(template.count("{{DATA}}") == 1, "template")
    return template.replace(
        "{{DATA}}",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=int, choices=(1, 2, 3, 4), default=4)
    print(build(parser.parse_args().panels), end="")
