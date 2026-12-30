"""Encode the paired path scores with explicit competitors and outcomes."""

import json

from experiments.cale import pivot_ferry_report as r
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def build(root=r.p.ROOT):
    ref = preflight.read(root / "pivot-ferry.json")
    hashes = {}
    rows = {}
    for job in range(3):
        data = r.r.screen.raw.read(root / f"pivot-384/ferry-{job}.json", hashes)
        for batch, row in zip(r.p.layout(job), data["rows"], strict=True):
            for j, w in enumerate(batch["words"]):
                frame = batch["frame"]
                target = ord(w[0 if frame == "first" else -1]) - 65
                dest = rows.setdefault(w[:4], {"panel": batch["panel"]})
                check(
                    frame + w[-1] not in dest and dest["panel"] == batch["panel"],
                    "duplicate",
                )
                scores = []
                for k in r.p.SCORES:
                    a = row["scores"][k]
                    top = a["top"][j][0]
                    u, v = a["values"][j]
                    gap = a["letters"][j][target] - (v if top == target + 32 else u)
                    scores.append([top if u > v else -1, gap])
                dest[frame + w[-1]] = scores
    check(
        len(rows) == 192
        and all(len(d) == 7 for d in rows.values())
        and all(ref["hashes"][k] == v for k, v in hashes.items())
        and ref["spec"] == r.p.spec(),
        "path references",
    )
    result = json.dumps(
        {"rows": rows, "summary": ref, "arms": r.p.SCORES},
        separators=(",", ":"),
        allow_nan=False,
    )
    template = (root / "pivot-ferry.html.in").read_text()
    check("<" not in result and template.count("@@DATA@@") == 1, "safe payload")
    styles = (
        (root / "pivot-atlas.html.in")
        .read_text()
        .split("<style>")[1]
        .split("</style>")[0]
    )
    return template.replace("@@STYLE@@", styles).replace("@@DATA@@", result)


if __name__ == "__main__":
    print(build(), end="")
