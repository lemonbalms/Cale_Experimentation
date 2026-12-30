"""Generate a local, self-contained measurement viewer with no item-level records."""

import json

from experiments.cale import pivot_quince as p
from experiments.cale.causal_stats import check


def build(report, root=p.ROOT):
    check(
        report["tails"] == p.TAILS
        and len(report["panels"]) == len(report["votes"]) == 120,
        "complete report",
    )
    data = {k: report[k] for k in ("panels", "votes")}
    data["labels"] = list(p.EFFECTS)
    template = (root / "pivot-quince.html.in").read_text()
    check(template.count("__RESULTS__") == 1, "template")
    return template.replace(
        "__RESULTS__",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", "\\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(json.loads((p.ROOT / "pivot-quince.json").read_bytes())), end="")
