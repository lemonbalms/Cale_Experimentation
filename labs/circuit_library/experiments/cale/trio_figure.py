"""Render an offline selector from checked four-way scores, including misses."""

import json
import sys

from experiments.cale import lab_plan, preflight, trio_context, trio_data, trio_report
from experiments.cale import trio_plan as p
from experiments.cale.causal_stats import check


def corners():
    labels = {
        sum(1 << p.TARGET.index(i) for i in sites): name
        for name, sites in p.CUBE.items()
    }
    return [
        ["l", *("pass." + labels[i] for i in range(1, 8))],
        [*("cut." + labels[7 - i] for i in range(7)), "u1"],
    ]


def render(root, report=None):
    if report is None:
        report = trio_report.main(root)
    check(report == preflight.read(root / "trio-report.json"), "aggregate")
    raw, hashes = trio_data.load(root, "edit")
    check(
        report["hashes"] == hashes and report["rules"] == lab_plan.digest(p.RULES),
        "sealed inputs",
    )
    rows = {}
    for group, seeds in p.COHORTS.items():
        items = []
        for s in seeds:
            prompts = p.generate(s)
            for i, r in enumerate(raw[s]):
                x = prompts[4 * i]
                items.append(
                    {
                        "question": x["question"],
                        "options": x["options"],
                        "letters": x["letters"],
                        "scores": r["scores"],
                    }
                )
        rows[group] = items
    check(not report["verdict"]["route"], "unexpected gate for this report")
    exploration = trio_context.main(root)
    check(exploration == preflight.read(root / "trio-context.json"), "context summary")
    obj = {
        "rows": rows,
        "corners": corners(),
        "verdict": report["verdict"],
        "context": exploration["groups"],
    }
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = (root / "trio_view.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "template")
    return template.replace("@@DATA@@", raw.replace("<", r"\u003c"))


if __name__ == "__main__":
    sys.stdout.write(render(p.ROOT))
