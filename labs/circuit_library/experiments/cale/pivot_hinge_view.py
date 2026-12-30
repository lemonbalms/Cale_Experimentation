"""Render the frozen response and weight tests as a self-contained figure."""

import hashlib
import json
import math

from experiments.cale import pivot_chord as chord
from experiments.cale import pivot_hinge as p
from experiments.cale import pivot_lattice as lattice
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def report(root, key, num, previous, plan, previous_num):
    d = preflight.read(root / f"pivot-{key}.json")
    names = {f"pivot-{previous}.json"} | {
        f"pivot-{n}/{label}-{j}.json"
        for n, label in ((num, key), (previous_num, previous))
        for j in range(3)
    }
    check(
        d["spec"] == plan.spec()
        and d["hashes"][f"pivot-{previous}.json"] == plan.PRIOR
        and set(d["hashes"]) == names,
        "frozen study",
    )
    check(
        all(
            hashlib.sha256((root / k).read_bytes()).hexdigest() == v
            for k, v in d["hashes"].items()
        ),
        "replay inputs",
    )
    return d


def build(root=p.ROOT):
    a = report(root, "ruler", 403, "twin", p.prev, 402)
    b = report(root, "hinge", 404, "ruler", p, 403)
    test = report(root, "chord", 405, "ruler", chord, 403)
    calibrated = report(root, "lattice", 406, "ruler", lattice, 403)
    figs = {}
    for case, c in a["cells"].items():
        sweep = {}
        for m in ("loss", "cue", "lead", "diff", "clean"):
            values = c["values"]["J." + m]
            sweep[m] = [values[k] for k in p.prev.SWEEP]
        figs[case] = {"values": sweep, "checks": c["verdict"]}

    def wins(k, study):
        frame = k.rsplit(".", 1)[0] + ".last"
        return {
            key: rec[k[-1]]["wins"]
            for key, rec in study["frames"][frame]["scores"].items()
        }

    def errors(study, k):
        group, verb, _, _ = k.split(".")
        by_cue = {}
        for cue in ("first", "last"):
            values = [
                v
                for word in ("Reply", "Answer")
                for row in study["frames"][f"{group}.{verb}.{word}.{cue}"]["geometry"]
                for mods in row.values()
                for v in mods.values()
            ]
            by_cue[cue] = [
                max(abs(x - 1) for x, y in values),
                max(abs(y) for x, y in values),
            ]
        return by_cue

    def reduce(study):
        return {
            k: {
                "means": v["means"],
                "wins": wins(k, study),
                "errors": errors(study, k),
                "checks": v["verdict"],
                "eligible": v["eligible"],
                "valid": v["valid"],
            }
            for k, v in study["cells"].items()
        }

    def dot(x, y):
        return sum(a * b for a, b in zip(x, y, strict=True))

    axes = a["axes"]
    angle = math.degrees(math.acos(dot(axes["JB"], axes["JD"])))
    check(
        len(figs) == 8
        and len(b["cells"]) == len(test["cells"]) == len(calibrated["cells"]) == 24,
        "complete panels",
    )
    data = {
        "angle": angle,
        "factors": list(p.prev.SWEEP.values()),
        "curve": figs,
        "patch": reduce(b),
        "chord": reduce(test),
        "lattice": reduce(calibrated),
        "counts": [
            sum(
                row["diagnostics"][name]["pass"]
                for row in calibrated["frames"].values()
            )
            for name in ("matrix_control", "fixed_control", "geometry")
        ],
    }
    template = (root / "pivot-hinge.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "template")
    return template.replace(
        "@@DATA@@",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
