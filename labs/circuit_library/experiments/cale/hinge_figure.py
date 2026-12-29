"""Render a portable Korean viewer using verified A–D scores, including failures."""

import json
import sys
from pathlib import Path

from experiments.cale import hinge_report as report
from experiments.cale import preflight
from experiments.cale.causal_stats import check

p = report.p


def payload(root):
    audit = preflight.read(root / "hinge-audit.json")
    check(audit == report.main(root), "audit has changed")
    rows, _ = report.data.collect(root, "edit")
    entries = []
    for group, seeds in p.COHORTS.items():
        for seed in seeds:
            source = p.generate(seed)
            for k, case in enumerate(rows[seed]):
                a, b, c, second, flip = (source[k * 16 + r] for r in p.ROWS)
                check(
                    a["options"] == b["options"] == c["options"]
                    and second["letters"] == a["letters"]
                    and flip["letters"] == b["letters"],
                    "layout",
                )
                entries.append(
                    {
                        "group": group,
                        "seed": seed,
                        "k": k,
                        "question": a["question"],
                        "options": a["options"],
                        "letters": a["letters"],
                        "scores": {m: run["scores"] for m, run in case.items()},
                        "prefix": {
                            m: run["checks"]["prefix23"] for m, run in case.items()
                        },
                        "outside": {
                            m: run["checks"]["outside24"] for m, run in case.items()
                        },
                    }
                )
    check(len(entries) == 192, "size")
    return {"decision": audit["decision"], "rows": entries}


def render(root):
    template = (root / "hinge_view.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "placeholder")
    raw = json.dumps(
        payload(root), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return template.replace("@@DATA@@", raw.replace("<", r"\u003c"))


if __name__ == "__main__":
    page = render(p.ROOT)
    if len(sys.argv) == 2:
        Path(sys.argv[1]).write_text(page)
    else:
        sys.stdout.write(page)
