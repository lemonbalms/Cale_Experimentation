"""Serialize only checked scores, public prompts, and summary diagnostics."""

import json
from pathlib import Path

from experiments.cale import keypath_data as data
from experiments.cale import keypath_plan as p
from experiments.cale import keypath_report as report
from experiments.cale import readmap
from experiments.cale.causal_stats import check


def render(root, audit=None):
    if audit is None:
        audit = report.main(root)
    check(audit == p.preflight.read(p.ROOT / "keypath-report.json"), "summary drift")
    edits, hashes = data.load(root, "edit")
    check(
        audit["hashes"] == hashes and audit["rules"] == p.lab_plan.digest(p.RULES),
        "model outputs",
    )
    panels = {}
    for group, seeds in p.COHORTS.items():
        out = []
        for seed in seeds:
            prompts = p.generate(seed)[::4]
            for x, row in zip(prompts, edits[seed], strict=True):
                out.append(
                    {
                        "question": x["question"],
                        "options": x["options"],
                        "letters": x["letters"],
                        "z": row["scores"],
                    }
                )
        panels[group] = out
    pilot = readmap.main(root)
    check(pilot == p.preflight.read(p.ROOT / "readmap-report.json"), "pilot drift")
    trials, _, _ = readmap.collect(root, "238")
    labels = [
        v["letters"]
        for s in p.trio_plan.COHORTS["238"]
        for v in p.trio_plan.generate(s)[::4]
    ]
    raw = json.dumps(
        {
            "panels": panels,
            "audit": audit,
            "pilot": pilot,
            "cases": trials,
            "labels": labels,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    template = Path(__file__).with_name("keypath_view.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "template")
    return template.replace("@@DATA@@", raw.replace("<", r"\u003c"))


if __name__ == "__main__":
    print(render(p.ROOT), end="")
