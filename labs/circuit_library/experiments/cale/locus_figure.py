"""Build an offline inspection tool from verified A–D logits only."""

import json
from pathlib import Path

from experiments.cale import locus_followup
from experiments.cale import locus_plan as p
from experiments.cale import locus_redirect as redirect
from experiments.cale import locus_report as report
from experiments.cale.causal_stats import check


def render(root, audit=None):
    if audit is None:
        audit = report.main(root)
    check(audit == p.preflight.read(p.ROOT / "locus-report.json"), "summary drift")
    raw, hashes = report.checked(root)
    check(
        hashes == audit["hashes"] and audit["rules"] == p.lab_plan.digest(p.RULES),
        "signatures",
    )
    groups = {}
    for group, seeds in p.COHORTS.items():
        rows = []
        for seed in seeds:
            for example, r in zip(p.generate(seed)[::4], raw[seed], strict=True):
                rows.append(
                    {
                        "q": example["question"],
                        "numbers": example["list"],
                        "options": example["options"],
                        "letters": example["letters"],
                        "w": r["weights"],
                        "k": r["paths"],
                    }
                )
        groups[group] = rows
    followup = locus_followup.main(root)
    check(
        followup == p.preflight.read(p.ROOT / "locus-followup.json"), "follow-up drift"
    )
    redirected = redirect.main(root)
    check(redirected == p.preflight.read(p.ROOT / "locus-redirect.json"), "pilot drift")
    pilot_rows = [None] * 48
    for j in range(3):
        trial = p.preflight.read(root / redirect.PANEL / f"redirect-{j}.json")
        pilot_rows[j::3] = trial["rows"]
    letters = [r["letters"] for r in redirect.trio_plan.generate(redirect.SEED)[::4]]
    pilot = {"labels": letters, "rows": pilot_rows, "report": redirected}
    raw = json.dumps(
        {"rows": groups, "audit": audit, "followup": followup, "pilot": pilot},
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    source = Path(__file__).with_name("locus_view.html.in").read_text()
    check(source.count("@@DATA@@") == 1, "template")
    return source.replace("@@DATA@@", raw.replace("<", r"\u003c"))


if __name__ == "__main__":
    print(render(p.ROOT), end="")
