"""Offline comparison of all 32 arms, with exact item and source identities."""

import hashlib
import json

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_figure as view
from experiments.cale import pivot_format as formats
from experiments.cale import pivot_pair as pair
from experiments.cale import pivot_relay_report as rr
from experiments.cale.causal_stats import check


def build(root=pair.ROOT):
    panels = {}
    for p, k in (
        (pair, "pair"),
        (formats.Study("fixed"), "fixed"),
        (formats.Study("shift"), "shift"),
    ):
        summary = preflight.read(root / f"pivot-{k}.json")
        check(summary["plan"] == lab_plan.digest(p.PLAN), "plan")
        ordered = [None] * 384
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
        for i, (g, words) in enumerate(zip(p.GROUPS, p.panels(), strict=True)):
            cohort = summary["cohorts"][g]
            prompts = {}
            for j, l in enumerate("AB"):
                start = 192 * i + 96 * j
                records = ordered[start : start + 96]
                items = rr.decode(words, records, p.ARMS, p.REPLAYS)
                check(rr.summarize(items) == cohort["scores"][l], "score totals")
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
                "arms": p.ARMS,
                "prompts": prompts,
                "gate": {
                    l: (
                        [v["pass"]]
                        if p is pair
                        else [v[c]["pass"] for c in formats.LAYOUTS]
                    )
                    for l, v in cohort["gate"].items()
                },
            }
    obj = json.dumps(panels, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    check("<" not in obj, "unsafe label")
    return (root / "pivot-slots.html.in").read_text().replace("@@DATA@@", obj)


if __name__ == "__main__":
    print(build(), end="")
