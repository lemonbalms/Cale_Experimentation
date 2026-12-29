"""Render measured eight-way examples, aggregated over each printed slot or one pair."""

import json

from experiments.cale import lab_plan, preflight
from experiments.cale import match_plan as p
from experiments.cale import split_context as sc
from experiments.cale.causal_stats import check


def build():
    report = preflight.read(p.ROOT / "split-context.json")
    native = preflight.read(p.ROOT / "match-native.json")
    original = preflight.read(p.ROOT / "match-audit.json")
    check(
        report["protocol"] == lab_plan.digest(sc.plan.PLAN)
        and lab_plan.digest(native) == sc.plan.PLAN["originals"]
        and lab_plan.digest(original) == sc.plan.PLAN["audit"],
        "reference drift",
    )
    data = {}
    for group in p.COHORTS:
        trials, slots = sc.read(group, native[group], original["groups"][group])
        rows = [r for seed in p.COHORTS[group] for r in p.generate(seed)[::2]]
        scores = sc.cube(
            trials[1]["base"],
            {bit: trial["live.edit"] for bit, trial in trials.items()},
        )
        data[group] = {}
        for s in range(4):
            values = scores[slots == s]
            ref = report["groups"][group]["live"][str(s)]
            check(
                sc.patterns(sc.WIN(values), s) == ref["patterns"]
                and sc.margin(values, s).mean(0).tolist() == ref["mean_margins"],
                "viewer aggregate",
            )
            items = [
                r for r, slot in zip(rows, slots.flatten(), strict=True) if slot == s
            ]
            data[group][s] = {
                "examples": [
                    [r["id"], r["list"], r["letters"], r["options"], r["suffix"]]
                    for r in items
                ],
                "scores": values.tolist(),
            }
    template = (p.ROOT / "split_context_view.html.in").read_text()
    check(template.count("{{RAW}}") == 1, "template")
    return template.replace(
        "{{RAW}}",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
