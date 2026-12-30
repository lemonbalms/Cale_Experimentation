"""Generate a local, self-contained measurement viewer with no item-level records."""

import json

from experiments.cale import pivot_pecan as p
from experiments.cale.causal_stats import check


def build(report, root=p.ROOT):
    check(
        report["tails"] == p.TAILS
        and len(report["panels"]) == len(report["votes"]) == 64,
        "complete report",
    )
    data = {k: report[k] for k in ("panels", "votes")}
    data["panels"] = {
        k: {
            m: z[m] for m in ("scores", "n", "reader_flips", "follow", "complete_stems")
        }
        for k, z in data["panels"].items()
    }
    template = (root / "pivot-pecan.html.in").read_text()
    check(template.count("__RESULTS__") == 1, "template")
    return template.replace(
        "__RESULTS__",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", "\\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(json.loads((p.ROOT / "pivot-pecan.json").read_bytes())), end="")
