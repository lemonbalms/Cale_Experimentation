"""Offline view of every measured component combination and attention swap."""

import json
import sys

from experiments.cale import limb_report as report
from experiments.cale import limb_trace, preflight
from experiments.cale.causal_stats import check

p = report.p


def payload(root):
    audit = report.main(root)
    check(audit == preflight.read(root / "limb-report.json"), "inconsistent audit")
    edits, _ = report.data.load(root, "edit")
    rows = []
    for g, seeds in p.COHORTS.items():
        for seed in seeds:
            panels = p.generate(seed)
            for i, record in enumerate(edits[seed]):
                q = panels[4 * i]
                rows.append(
                    {
                        "group": g,
                        "seed": seed,
                        "k": i,
                        "question": q["question"],
                        "options": q["options"],
                        "letters": q["letters"],
                        "scores": record["scores"],
                        "changed": record["checks"]["changed"],
                    }
                )
    traces = limb_trace.main(root)
    check(traces == preflight.read(root / "limb-trace.json"), "inconsistent traces")
    curves = {
        g: traces["groups"][limb_trace.PANELS[seeds[0]]]
        for g, seeds in p.COHORTS.items()
    }
    return {"rows": rows, "verdict": audit["verdict"], "curves": curves}


def render(root):
    template = (root / "limb_view.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "placeholder")
    data = json.dumps(
        payload(root), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return template.replace("@@DATA@@", data.replace("<", r"\u003c"))


if __name__ == "__main__":
    sys.stdout.write(render(p.ROOT))
