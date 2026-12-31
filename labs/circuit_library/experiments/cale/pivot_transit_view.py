"""Render the actual signed margins and descriptive decision counts offline."""

import json

from experiments.cale import full
from experiments.cale import pivot_transit as p
from experiments.cale.causal_stats import check


def compact(raw):
    check(raw["arms"] == list(p.ARMS) and len(raw["contexts"]) == 2, "design")
    groups = []
    for ctx in raw["contexts"]:
        frame = {"eligible": ctx["eligible"]}
        counts = ctx["decisions"]
        base = counts["native"]
        for k, v in counts.items():
            check(
                v["won"] == base["won"] + v["gained"] - v["lost"]
                and v["shared"] <= min(v["reverse"], counts["late"]["reverse"]),
                "decision balance",
            )
            if k.endswith(".only"):
                check(v["both"] <= v["shared"], "intersection")
        frame["events"] = {
            k: {
                key: v[key]
                for key in ("lost", "gained", "won", "reverse", "shared", "asymmetric")
            }
            for k, v in counts.items()
        }
        for key in ("near", "far"):
            tests = ctx[key]["tests"]
            passed = {k: tests[k]["pass"] for k in p.TESTS}
            serial = ctx["eligible"] and all(list(passed.values())[:13])
            dominant = serial and all(passed.values())
            check(
                serial == ctx[key]["serial"] and dominant == ctx[key]["dominant"],
                "gates",
            )
            stats = ctx[key]["values"]
            check(set(stats) == set(p.ARMS), "coverage")
            frame[key] = {
                "serial": serial,
                "dominant": dominant,
                "tests": passed,
                "values": {k: [v["value"], *v["interval"]] for k, v in stats.items()},
            }
        groups.append(frame)
    for key in ("serial", "dominant"):
        check(
            raw["verdict"][key]
            == all(c[m][key] for c in groups for m in ("near", "far")),
            "contexts",
        )
    return {"groups": groups, "verdict": raw["verdict"]}


def render(raw):
    text = (p.ROOT / "pivot-transit.html.in").read_text()
    check(text.count("__DATA__") == 1, "reader")
    return text.replace(
        "__DATA__",
        json.dumps(compact(raw), allow_nan=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        ),
    )


if __name__ == "__main__":
    full.atomic(
        p.ROOT / "pivot-transit.html",
        render(json.loads((p.ROOT / "pivot-transit.json").read_bytes())),
    )
