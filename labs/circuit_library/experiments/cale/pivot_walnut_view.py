"""Generate a local, self-contained measurement viewer with no item-level records."""

import json

from experiments.cale import pivot_walnut as p
from experiments.cale.causal_stats import check


def build(report, root=p.ROOT):
    check(
        report["tails"] == p.TAILS
        and len(report["panels"]) == len(report["votes"]) == 8,
        "complete report",
    )
    data = {key: report[key] for key in ("effects", "votes")}
    data["panels"] = {
        k: {
            m: z[m]
            for m in (
                "scores",
                "patterns",
                "reader_flips",
                "disagreement",
                "destinations",
            )
        }
        for k, z in report["panels"].items()
    }
    template = (root / "pivot-walnut.html.in").read_text()
    check(template.count("__RESULTS__") == 1, "template")
    return template.replace(
        "__RESULTS__",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", "\\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(json.loads((p.ROOT / "pivot-walnut.json").read_bytes())), end="")
