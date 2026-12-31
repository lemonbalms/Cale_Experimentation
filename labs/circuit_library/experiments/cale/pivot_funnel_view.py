"""Package evaluated numeric cells and all genuine switch cases for an offline reader."""

import json
import math

from experiments.cale import full
from experiments.cale import pivot_funnel_report as r
from experiments.cale.causal_stats import check

p = r.p
HEADS = ("p", "c", "a", "b", "u", "v")
KEYS = (
    "source",
    "p123",
    "pOff",
    "rest",
    "pairOnly",
    "pairStop",
    "pairRead",
    "pairBlock",
    *(k + s for k in r.CUTS for s in ("Only", "Stop")),
)


def validate_case(t):
    w = t["letters"]
    check(
        len(w) == 6
        and w.isascii()
        and w.isalpha()
        and w.isupper()
        and w[5 * t["indices"][2]] == t["target"],
        "letters",
    )
    a = t["winners"]
    check(
        all(
            len(ids) == 2 and all(type(z) is int and z >= 0 for z in ids)
            for ids in a.values()
        ),
        "ids",
    )
    exact = (
        not any(t["ties"]["native"] + t["ties"]["source"])
        and a["native"] == a["source"][::-1]
    )
    check(t["exact"] == exact, "winner identity")
    if exact:
        check(
            type(t["competitor"]) is int
            and sorted(a["native"]) == sorted((ord(t["target"]) - 33, t["competitor"]))
            and t["competitor"] != ord(t["target"]) - 33,
            "wrong token",
        )
        for unit in ("nativeGap", "highGap"):
            g = t[unit]
            check(
                all(
                    len(g[k]) == 2 and all(math.isfinite(v) for v in g[k])
                    for k in (*r.TRACK, "arithmetic", "source", "native")
                ),
                "margin",
            )
            check(
                all(
                    abs(
                        g["arithmetic"][j]
                        - g["all"][j]
                        - g["allOff"][j]
                        + g["native"][j]
                    )
                    < 1e-7
                    for j in (0, 1)
                ),
                "sum",
            )


def compact(raw):
    check(
        raw["arms"] == list(p.ARMS)
        and len(raw["contexts"]) == 2
        and raw["count"] == 920,
        "design",
    )
    out = {
        "sets": p.SETS,
        "replay": raw["replay"],
        "groups": [],
        "results": raw["results"],
    }
    for c in raw["contexts"]:
        events = c["decisions"]
        base = events["native"]
        item = {
            "eligible": c["eligible"],
            "asymmetric": base["asymmetric"],
            "cases": c["cases"],
        }
        for s in p.SITES:
            lead = events[s + ".source"]
            check(
                sum(t["source"] == s for t in c["cases"]) == lead["reverse"],
                "all examples",
            )
            d = {"pattern": c["overlap"][s]["pattern"], "events": {}}
            for k in KEYS:
                v = events[s + "." + k]
                check(
                    v["won"] == base["won"] + v["gained"] - v["lost"]
                    and v.get("mediated", 0)
                    <= v["shared"]
                    <= min(lead["reverse"], v["reverse"]),
                    "ledger",
                )
                d["events"][k] = {
                    key: v[key]
                    for key in ("shared", "mediated", "reverse", "gained", "lost")
                    if key in v
                }
            for name in ("near", "far", "rival"):
                z = c[name]["bySource"][s]
                check(set(z["values"]) == set(p.arms_at(39)) | {"sumMix"}, "arms")
                d[name] = {
                    "v": {k: v["value"] for k, v in z["values"].items()},
                    "e": {k: v["value"] for k, v in z["errors"].items()},
                    "pass": z.get("passed", []),
                }
            item[s] = d
        out["groups"].append(item)
    for s in p.SITES:
        check(r.agreement(raw["contexts"], s) == raw["results"][s], "agreement")
    for c in [*out["groups"], out]:
        for t in c.get("cases", c.get("replay", [])):
            validate_case(t)
    return out


def render(raw):
    html = (p.ROOT / "pivot-funnel.html.in").read_text()
    check(html.count("__DATA__") == 1, "template")
    return html.replace(
        "__DATA__",
        json.dumps(
            compact(raw), allow_nan=False, ensure_ascii=False, separators=(",", ":")
        ).replace("<", "\\u003c"),
    )


if __name__ == "__main__":
    full.atomic(
        p.ROOT / "pivot-funnel.html",
        render(json.loads((p.ROOT / "pivot-funnel.json").read_bytes())),
    )
