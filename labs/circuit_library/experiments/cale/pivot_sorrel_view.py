"""Generate a local, self-contained measurement viewer with no item-level records."""

import json

from experiments.cale import pivot_sorrel as p
from experiments.cale.causal_stats import check


def build(report, root=p.ROOT):
    check(
        report["tails"] == p.TAILS
        and len(report["frames"]) == 64
        and len(report["votes"]) == 8,
        "complete report",
    )
    data = {
        "votes": report["votes"],
        "parameters": report["parameters"],
        "steps": p.STEPS,
        "words": p.WORDS,
        "frames": {},
    }
    for key, frame in report["frames"].items():
        outcomes = frame["outcomes"]
        names = report["checks"][
            int(key.split(".")[0]) if "0" not in report["checks"] else key.split(".")[0]
        ]["effects"]
        data["frames"][key] = {
            "scores": {
                k: [v["gap"], v["peer"], v["strict"], v["ties"]]
                for k, v in outcomes.items()
                if not k.endswith(".start")
            },
            "diff": {
                k: [r[3] for r in rows]
                for k, rows in zip(names, frame["mean"], strict=True)
            },
        }
    template = (root / "pivot-sorrel.html.in").read_text()
    check(template.count("__RESULTS__") == 1, "template")
    return template.replace(
        "__RESULTS__",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", "\\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(json.loads((p.ROOT / "pivot-sorrel.json").read_bytes())), end="")
