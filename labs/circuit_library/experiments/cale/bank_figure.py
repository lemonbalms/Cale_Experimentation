"""Render question pairs and the measured outcomes of each intervention locally."""

import json
import sys

from experiments.cale import bank_audit as report
from experiments.cale import bank_report, preflight
from experiments.cale.causal_stats import check

p = report.p


def prompt(r):
    return {k: r[k] for k in ("question", "options", "letters")}


def payload(root):
    probe = bank_report.main(root)
    audit = report.main(root)
    check(
        probe == preflight.read(root / "bank-audit.json")
        and audit == preflight.read(root / "bank-transfer.json"),
        "audit mismatch",
    )
    rows, _ = report.data.load(root, "edit")
    entries = []
    for g, seeds in p.COHORTS.items():
        for s in seeds:
            source = p.generate(s)
            for k, record in enumerate(rows[s]):
                entries.append(
                    {
                        "group": g,
                        "seed": s,
                        "index": k,
                        "recipient": prompt(source[16 * k]),
                        "donor": prompt(source[16 * k + 12]),
                        "scores": record["scores"],
                        "cos": record["checks"]["cosine"],
                    }
                )
    check(len(entries) == 192, "pairs")
    return {"rows": entries, "decision": audit["decision"], "onsets": probe["onsets"]}


def render(root):
    src = (root / "bank_view.html.in").read_text()
    check(src.count("@@DATA@@") == 1, "placeholder")
    data = json.dumps(
        payload(root), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return src.replace("@@DATA@@", data.replace("<", r"\u003c"))


if __name__ == "__main__":
    sys.stdout.write(render(p.ROOT))
