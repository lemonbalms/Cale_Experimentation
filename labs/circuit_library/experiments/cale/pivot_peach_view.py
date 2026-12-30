"""Offline mixer mediator report. Embed aggregated diagnostics only."""

import json

from experiments.cale import pivot_peach as p
from experiments.cale.causal_stats import check


def compact(report):
    panels = {
        tag: {k: v[0] for k, v in rec["intervals"].items()}
        for tag, rec in report["panels"].items()
    }
    check(
        len(panels) == 512
        and len(report["counts"]) == 224
        and len(report["calibration"]) == 256,
        "complete settings",
    )
    return {
        "panels": panels,
        "counts": report["counts"],
        "calibration": report["calibration"],
    }


def build(root=p.ROOT):
    r = json.loads((root / "pivot-peach.json").read_bytes())
    n = (
        len(p.PANELS)
        * len(p.FRAMES)
        * 2
        * len(p.CHANNELS)
        * len(p.MATRICES)
        * (len(p.READS) + len(p.CUES) // 2)
        * len(p.EFFECTS)
        * 6
    )
    check(r["count"] == n and r["spec"] == p.spec(), "verified inputs")
    src = (root / "pivot-peach.html.in").read_text()
    check(src.count("__DATA__") == 1, "template")
    return src.replace(
        "__DATA__",
        json.dumps(compact(r), allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
