"""Render only paired estimates, verdicts and aggregate counts into the offline view."""

import json
import math

from experiments.cale import full
from experiments.cale import pivot_waypoint as p
from experiments.cale.causal_stats import check


def compact(row):
    out = {
        "n": row["cells"],
        "valid": row["valid"],
        "common": row["common"],
        "pairs": row["pairs"],
    }
    for metric in p.OUTCOMES:
        source = row[metric]
        ci = source["ci"]
        check(
            math.isclose(ci["total"][1], ci["home"][1] + ci["away"][1], abs_tol=1e-8),
            "endpoint contrast",
        )
        out[metric] = {key: source[key] for key in ("passed", "split", "original")}
        out[metric]["ci"] = {
            k: v
            for k, v in ci.items()
            if k in ("home", "away", "total") or k.endswith((".put", ".back"))
        }
    for key in ("live", "direct"):
        out[key] = {}
        for k, e in row[key].items():
            check(
                e["n"] == 2 * row["pairs"]
                and e["won"]
                == row[key]["native" if key == "direct" else "home"]["won"]
                + e["gained"]
                - e["lost"],
                "winner accounting",
            )
            out[key][k] = {
                name: e[name] for name in ("won", "lost", "gained", "n", "endShift")
            }
    return out


def prepare(d):
    check(d["directions"] == p.TAILS and len(d["rows"]) == 24, "direction count")
    panels = [d["primary"], *d["backgrounds"], *d["panels"]]
    check([v["cells"] for v in panels] == [16, 8, 8, 8, 8, 8], "selection size")
    return {"layers": list(p.LAYERS), "groups": [compact(row) for row in panels]}


def render(data):
    template = (p.ROOT / "pivot-waypoint.html.in").read_text()
    check(template.count("__DATA__") == 1, "template")
    return template.replace(
        "__DATA__",
        json.dumps(
            data,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).replace("<", "\\u003c"),
    )


if __name__ == "__main__":
    full.atomic(
        p.ROOT / "pivot-waypoint.html",
        render(prepare(json.loads((p.ROOT / "pivot-waypoint.json").read_bytes()))),
    )
