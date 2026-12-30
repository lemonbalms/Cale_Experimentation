"""Offline paired precision report. Embed aggregated diagnostics only."""

import json

from experiments.cale import pivot_mango as p
from experiments.cale.causal_stats import check


def compact(report):
    panels = {}
    for tag, v in report["panels"].items():
        panels[tag] = {
            k: v[k]
            for k in (
                "results",
                "increments",
                "allocation",
                "blind_equal",
                "endpoint_disagreements",
            )
        }
    check(len(panels) == 160 and len(report["counts"]) == 80, "complete settings")
    return {"panels": panels, "counts": report["counts"]}


def build(root=p.ROOT):
    r = json.loads((root / "pivot-mango.json").read_bytes())
    n = (
        len(p.PANELS)
        * len(p.FRAMES)
        * 2
        * len(p.CHANNELS)
        * len(p.MATRICES)
        * len(p.PAIRS)
        * 2
    )
    check(r["count"] == n and r["spec"] == p.spec(), "verified inputs")
    src = (root / "pivot-mango.html.in").read_text()
    check(src.count("__DATA__") == 1, "template")
    return src.replace(
        "__DATA__",
        json.dumps(compact(r), allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
