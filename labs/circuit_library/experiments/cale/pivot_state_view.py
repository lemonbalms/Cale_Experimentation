"""Build a self-contained view from hashed score records and re-audited write traces."""

import json

from experiments.cale import pivot_norm_report as norm
from experiments.cale import pivot_state_report as state
from experiments.cale import pivot_value_view as view
from experiments.cale import preflight
from experiments.cale.causal_stats import check

ROOT = view.ROOT


def collect(report, root):
    study = report.p.Study()
    panels = view.scores(study, root)
    summary = preflight.read(root / f"pivot-{study.key}.json")
    traces = [None] * 384
    for job in range(3):
        path = root / f"pivot-{study.GROUPS[0]}/{study.key}-{job}.json"
        traces[job::3] = preflight.read(path)["audit"]
    for i, (tag, panel) in enumerate(panels.items()):
        cohort = summary["cohorts"][tag]
        audits = {}
        for j, l in enumerate("AB"):
            start = (2 * i + j) * 96
            audits[l] = report.audit(traces[start : start + 96])
        check(audits == cohort["audit"], "audit mismatch")
        panel["audit"] = audits
    return panels


def build(root=ROOT):
    data = collect(state, root) | collect(norm, root)
    check(
        len({frozenset(word) for panel in data.values() for word in panel["words"]})
        == 384,
        "duplicated lists",
    )
    obj = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    check("<" not in obj, "unsafe data")
    return (root / "pivot-state.html.in").read_text().replace("@@DATA@@", obj)


if __name__ == "__main__":
    print(build(), end="")
