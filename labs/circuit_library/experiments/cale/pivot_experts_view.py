"""Offline view of matched clean-subtracted rival margins on five-letter stems."""

import json

import numpy as np

from experiments.cale import pivot_dispatch as first
from experiments.cale import pivot_injection as second
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def example(root):
    # The only naturally incorrect item. Compare A with the actual winner E,
    # which lies outside the three rivals used in the primary statistic.
    labels = (
        "clean",
        "target.fixed",
        "target.routed",
        "target.live",
        "control.live",
        "cut",
    )
    rows = []
    for j, groups in second.GROUPS.items():
        record = preflight.read(root / f"pivot-{groups[0]}/injection-0.json")
        words = record["pairs"][1][24]
        check(words[3] == "IZVQA" and record["shift"] == j, "example identity")
        scores = record["scores"][56]["scores"]
        vals = []
        for name in labels:
            index = second.I[name] * 4 + 3
            check(set(scores["top"][index]) == {32, 36}, "A and E")
            letters = scores["letters"][index]
            vals.append(letters[0] - letters[4])
        rows.append([words[(3 + j) % 4][-1], vals])
    return rows


def build(root=first.ROOT):
    data = []
    for plan, kind in ((first, "dispatch"), (second, "injection")):
        result = preflight.read(root / f"pivot-{kind}.json")
        check(result["plan"] == plan.frozen()["plan"], "changed inputs")
        panels = []
        for i, cohort in enumerate(("A", "B")):
            src = result["cohorts"][cohort]
            groups = []
            for family in first.ENDS:
                indices = [
                    j
                    for j, ws in enumerate(plan.PLAN["panels"][1 + i])
                    if {w[-1] for w in ws} == set(family)
                ]
                check(len(indices) == 24, "stratum")
                groups.append(
                    [
                        [
                            plan.PLAN["panels"][1 + i][j],
                            *[
                                [
                                    src["prefixes"]["margin"][name][path][j]
                                    for path in plan.PATHS
                                ]
                                for name in ("target", "control")
                            ],
                        ]
                        for j in indices
                    ]
                )
            col = plan.PATHS.index("live")
            mean = np.mean([a[col] - b[col] for group in groups for _, a, b in group])
            check(
                abs(mean - src["tests"]["live.adjusted.margin"]["mean"]) < 1e-8,
                "adjusted average",
            )
            panels.append(groups)
        data.append(panels)
    template = (root / "pivot-experts.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "placeholder")
    return template.replace("@@EXAMPLE@@", json.dumps(example(root))).replace(
        "@@DATA@@", json.dumps(data, separators=(",", ":"), allow_nan=False)
    )


if __name__ == "__main__":
    print(build(), end="")
