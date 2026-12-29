"""Offline comparison of location and reader identity with original item scores."""

import hashlib
import json

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_content as content
from experiments.cale import pivot_figure as view
from experiments.cale import pivot_relay_report as rr
from experiments.cale import pivot_route as route
from experiments.cale.causal_stats import check


def build(root=route.ROOT):
    panels = {}
    for k in (*route.GROUPS, "parts"):
        p = content.Study() if k == "parts" else route.Study(k)
        summary = preflight.read(root / f"pivot-{k}.json")
        check(summary["plan"] == lab_plan.digest(p.PLAN), "plan")
        ordered = [None] * 384
        audits = [None] * 384
        for job in range(3):
            name = f"pivot-{p.GROUPS[0]}/{k}-{job}.json"
            file = root / name
            check(
                hashlib.sha256(file.read_bytes()).hexdigest()
                == summary["hashes"][name],
                "score identity",
            )
            z = preflight.read(file)
            check(all(z[n] == v for n, v in p.metadata(job).items()), "input identity")
            ordered[job::3] = z["scores"]
            audits[job::3] = z["audit"]
        for i, (g, words) in enumerate(zip(p.GROUPS, p.panels(), strict=True)):
            cohort = summary["cohorts"][g]
            prompts, cuts, probes = {}, {}, {}
            for j, l in enumerate("AB"):
                start = 192 * i + 96 * j
                records = ordered[start : start + 96]
                items = rr.decode(words, records, p.ARMS, p.REPLAYS)
                check(rr.summarize(items) == cohort["scores"][l], "score totals")
                cuts[l] = [
                    [row[1:] for row in a["reads"]] for a in audits[start : start + 96]
                ]
                check(all(len(a) == 8 for a in cuts[l]), "missing layer")
                if k == "parts":
                    probes[l] = [
                        [row[1:] for row in a["projections"]]
                        for a in audits[start : start + 96]
                    ]
                    check(all(len(a) == 8 for a in probes[l]), "missing projection")
                prompts[l] = [
                    [
                        [
                            [
                                view.decision(r, w, t, 2 * m + t),
                                view.decision(r, w, 1 - t, 2 * m + t)[1],
                            ]
                            for m in range(32)
                        ]
                        for r, w in zip(records, words, strict=True)
                    ]
                    for t in range(2)
                ]
            panels[g] = {
                "words": words,
                "groups": p.PLAN["split"],
                "probes": probes,
                "examples": {
                    l: [case["indices"] for case in v]
                    for l, v in cohort["joint"].items()
                },
                "both": {
                    part: [
                        sorted(
                            set(cohort["joint"]["A"][t]["subsets"][part]["indices"])
                            & set(cohort["joint"]["B"][t]["subsets"][part]["indices"])
                        )
                        for t in (0, 1)
                    ]
                    for part in ("a", "b")
                },
                "arms": p.ARMS,
                "prompts": prompts,
                "cuts": cuts,
                "gate": {l: v["pass"] for l, v in cohort["gate"].items()},
                "replicated": summary["replicated"],
            }
    obj = json.dumps(panels, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    check("<" not in obj, "unsafe label")
    return (root / "pivot-route.html.in").read_text().replace("@@DATA@@", obj)


if __name__ == "__main__":
    print(build(), end="")
