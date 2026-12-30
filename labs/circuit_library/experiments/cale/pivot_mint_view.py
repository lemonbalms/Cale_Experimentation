"""Offline view of head weights, paired signals, whole-vocabulary decisions and controls."""

import json

from experiments.cale import pivot_mint as p
from experiments.cale.causal_stats import check


def build(report, root=p.ROOT):
    check(
        report["spec"] == json.loads((root / "pivot-mint-inputs.json").read_bytes())
        and report["tails"] == p.TAILS
        and len(report["frames"]) == 16,
        "study",
    )
    data = {k: report[k] for k in ("words", "panels", "matrix")}
    data["frames"] = {}
    for k, row in report["frames"].items():
        trial = report["trials"][k]
        data["frames"][k] = {
            "arms": {x: row["results"][x] for x in ("ref", *p.SITES)},
            "geometry": row["geometry"],
            "gates": row["gates"],
            "screen": row["screen"],
            "alignment": {x: row["signal"][x] for x in p.SITES},
            "controls": {
                name: v
                for name, v in zip(trial["labels"], trial["mean"], strict=True)
                if name.endswith(".gap")
            },
        }
    template = (root / "pivot-mint.html.in").read_text()
    check(template.count("__DATA__") == 1, "template")
    return template.replace(
        "__DATA__",
        json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(json.loads((p.ROOT / "pivot-mint.json").read_bytes())), end="")
