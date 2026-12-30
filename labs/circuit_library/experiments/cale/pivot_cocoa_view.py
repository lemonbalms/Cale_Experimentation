"""Offline inverse RMS and prediction report. Embed aggregated diagnostics only."""

import json

from experiments.cale import pivot_cocoa as p
from experiments.cale.causal_stats import check


def compact(report):
    check(len(report["panels"]) == 320 and len(report["counts"]) == 160, "panels")
    panels = {}
    for tag, obs in report["panels"].items():
        panels[tag] = {
            "means": {k: v[0] for k, v in obs["intervals"].items()},
            "signals": {
                k: {
                    m: [v["relative"], v["sign"], v["exact"]]
                    for m, v in methods.items()
                }
                for k, methods in obs["signals"].items()
            },
            "inverse": [
                {m: [v["relative"], v["sign"]] for m, v in methods.items()}
                for methods in obs["inverse"]
            ],
            "matched": obs.get("both_exact"),
            "native": obs.get("behavior"),
        }
    return {"panels": panels, "counts": report["counts"]}


def build(root=p.ROOT):
    r = json.loads((root / "pivot-cocoa.json").read_bytes())
    n = (
        len(p.PANELS)
        * len(p.FRAMES)
        // 2
        * 2
        * len(p.CHANNELS)
        * len(p.MATRICES)
        * (2 * len(p.SOURCES) + len(p.CUES))
        * (len(p.EFFECTS) * 6 + len(p.TARGETS) * len(p.ERROR_PAIRS) * 2)
    )
    check(r["count"] == n and r["spec"] == p.spec(), "verified inputs")
    src = (root / "pivot-cocoa.html.in").read_text()
    check(src.count("__DATA__") == 1, "template")
    return src.replace(
        "__DATA__",
        json.dumps(compact(r), allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
