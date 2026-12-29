"""Rebuild the offline layer selector solely from authenticated measurements."""

import json
import sys

from experiments.cale import duet_extra, preflight
from experiments.cale import duet_plan as p
from experiments.cale import duet_read as read
from experiments.cale import duet_report as report
from experiments.cale.causal_stats import check


def payload(root):
    audit = report.main(root)
    check(audit == preflight.read(root / "duet-report.json"), "main summary")
    probe = read.main(root)
    check(probe == preflight.read(root / "duet-read.json"), "read summary")
    drop = duet_extra.main(root)
    check(drop == preflight.read(root / "duet-extra.json"), "drop summary")
    trials, _ = report.data.load(root, "edit")
    rows = {}
    for g, seeds in p.COHORTS.items():
        group = []
        for s in seeds:
            prompts = p.generate(s)
            for k, v in enumerate(trials[s]):
                q = prompts[4 * k]
                group.append(
                    {
                        "k": k,
                        "seed": s,
                        "question": q["question"],
                        "letters": q["letters"],
                        "options": q["options"],
                        "scores": v["scores"],
                    }
                )
        rows[g] = group
    return {
        "rows": rows,
        "verdict": audit["verdict"],
        "tests": {
            tag: all(
                t["pass"]
                for group in audit["groups"].values()
                for k, t in group["tests"].items()
                if k.startswith(tag + ".")
            )
            for tag in ("joint.pass", "joint.cut", "control")
        },
        "bypasses": drop["groups"],
        "corners": report.CORNERS,
        "projections": {
            g: probe["groups"][read.PANELS[ss[0]]] for g, ss in p.COHORTS.items()
        },
    }


def render(root):
    template = (root / "duet_view.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "template")
    value = json.dumps(
        payload(root), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return template.replace("@@DATA@@", value.replace("<", r"\u003c"))


if __name__ == "__main__":
    sys.stdout.write(render(p.ROOT))
