"""Pack only per-panel aggregates and discovery means into a self-contained explorer."""

import json

from experiments.cale import pivot_fennel as p
from experiments.cale.causal_stats import check


def build(report, root=p.ROOT):
    check(
        report["spec"] == json.loads((root / "pivot-fennel-inputs.json").read_bytes())
        and report["tails"] == p.TAILS
        and len(report["frames"]) == 16,
        "design",
    )
    rows = {}
    for tag, t in report["trials"].items():
        fr = report["frames"][tag]
        group, cue, w = tag.split(".")
        key = group[:2] + "." + cue
        block = {}
        for i, k in enumerate(t["labels"]):
            gate = k.split(".")[0]
            block[k] = [
                t["mean"][i],
                t["interval"][0][i],
                t["interval"][1][i],
                fr["gates"][gate],
                t["verdict"][k],
                report["panels"][key + "." + w][k],
                report["words"][key][k],
            ]
        rows[tag] = {"results": block, "base": fr["live"]["ref"], "stats": fr["stats"]}
    rank = report["rank"]
    data = {
        "rows": rows,
        "ids": rank["groups"][0],
        "means": rank["means"],
        "passing": report["passing"],
    }
    src = (root / "pivot-fennel.html.in").read_text()
    check(src.count("__DATA__") == 1, "payload")
    return src.replace(
        "__DATA__",
        json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(json.loads((p.ROOT / "pivot-fennel.json").read_bytes())), end="")
