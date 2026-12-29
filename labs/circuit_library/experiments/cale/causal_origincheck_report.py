"""Confirm selected native-write candidates before any parameter changes."""

from experiments.cale import causal_origincheck as p
from experiments.cale import causal_originscan_report as prior
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

FROZEN = "fa9f287527445cc47d0ccd1a87637179332d3062ffe611be52aaf17551410a43"


def report(out):
    scan = preflight.read(out.parent / prior.p.NAME / "report.json")
    check(
        lab_plan.digest(scan) == p.RULES["locked"]
        and scan == prior.report(out.parent / prior.p.NAME),
        "nominees changed",
    )
    values, norms, summary = prior.load(out, p, FROZEN)
    results = prior.evaluate(values, norms, scan["nominees"])
    return {
        "rules": FROZEN,
        "summary": summary,
        "results": results,
        "passed": {k: v["passed"] for k, v in results.items()},
    }


if __name__ == "__main__":
    prior.grid.p.basis.prior.cli.main(p.NAME, report)
