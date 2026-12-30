"""Build an offline view using only summary statistics."""

import json

from experiments.cale import pivot_palm as p
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    report = json.loads((root / "pivot-palm.json").read_bytes())
    check(report["spec"] == p.spec() and report["count"] == 31680, "report")
    data = {k: report[k] for k in ("selected", "behavior", "intervals", "repeated")}
    data["eligible"] = {
        cue: all(
            frame["valid"]
            for name, frame in report["geometry"].items()
            if name.endswith("." + cue)
        )
        for cue in ("first", "last")
    }
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    template = (root / "pivot-palm.html.in").read_text()
    check(template.count("__RECORDS__") == 1, "template")
    return template.replace("__RECORDS__", raw)


if __name__ == "__main__":
    print(build(), end="")
