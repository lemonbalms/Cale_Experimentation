"""Bundle each decision with the audit for those same lists and layers."""

import json

import numpy as np

from experiments.cale import pivot_fork_report as fork
from experiments.cale import pivot_splice_report as splice
from experiments.cale import pivot_value_view as view
from experiments.cale import preflight
from experiments.cale.causal_stats import check

ROOT = view.ROOT


def check_native(panel, prompt, expected):
    raw = panel["arms"].index("clean")
    gaps = np.asarray([[r[raw][1] for r in row] for row in panel["trials"][prompt]]).T
    gate = splice.base.gate({"native": (gaps > 0).astype(int), "gap": gaps})
    check(gate == expected, "native accuracy")


def collect(report, study, root):
    data = view.scores(study, root)
    traces = [None] * 384
    for job in range(3):
        path = root / f"pivot-{study.GROUPS[0]}/{study.key}-{job}.json"
        traces[job::3] = preflight.read(path)["audit"]
    scores = preflight.read(root / f"pivot-{study.key}.json")
    check(splice.weights(root, study) == scores["filters"], "filter audit")
    summaries = []
    for g, (label, panel) in enumerate(data.items()):
        facts = scores["cohorts"][label]
        audit = {}
        for j, l in enumerate("AB"):
            check_native(panel, l, facts["gate"][l])
            start = (2 * g + j) * 96
            audit[l] = report.audit(traces[start : start + 96])
        check(audit == facts["audit"], "local checks")
        panel["audit"] = audit
        verdict = report.verdict(facts["gate"], facts["tests"], audit)
        check(verdict == facts["verdict"], "verdict")
        summaries.append(verdict)
    check(
        scores["replicated"] == {k: all(d[k] for d in summaries) for k in summaries[0]},
        "replication",
    )
    return data


def build(root=ROOT):
    panels = collect(splice, splice.p.Study(), root)
    for key in fork.p.GROUPS:
        panels.update(collect(fork, fork.p.Study(key), root))
    check(
        len({frozenset(w) for p in panels.values() for w in p["words"]}) == 576,
        "overlapping data",
    )
    raw = json.dumps(panels, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    check("<" not in raw, "unsafe content")
    return (root / "pivot-splice.html.in").read_text().replace("@@DATA@@", raw)


if __name__ == "__main__":
    print(build(), end="")
