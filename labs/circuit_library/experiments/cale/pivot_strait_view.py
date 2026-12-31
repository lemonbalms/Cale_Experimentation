"""Render only aggregate and condition statistics in an offline Korean reader."""

import json
from math import isclose

from experiments.cale import full
from experiments.cale import pivot_strait as p
from experiments.cale.causal_stats import check


def pack(stats, row):
    fields = [
        "whole",
        "gate",
        "wholeBefore",
        "wholeAfter",
        "gateBefore",
        "gateAfter",
        "peer",
        "peerGate",
        *(
            f"{mode}.{effect}.{s}"
            for mode in p.MODES
            for effect in ("put", "back")
            for s in (p.GROUPS if mode == "both" else p.REGIONS)
        ),
        *(f"map.{k}.{v}" for k in p.GROUPS for v in p.GROUPS),
    ]
    d = {k: stats[k] for k in ("flips", "verdict")}
    if not row and "recovery" in stats:
        d["recovery"] = stats["recovery"]
    d["effects"] = {k: stats["means" if row else "ci"][k] for k in fields}
    return d


def panel(rows, summary):
    check(
        len(rows) == 16 and sum(r["eligible"] for r in rows) == summary["eligible"],
        "panel",
    )
    out = {
        "eligible": summary["eligible"],
        "cells": [
            {k: r[k] for k in ("block", "word", "code", "cue", "eligible")}
            for r in rows
        ],
    }
    for stage in p.STAGES:
        out[stage] = {}
        for h in ("6", "7"):
            stats = summary[stage][h]
            cells = [r[stage][h] for r in rows]
            totals = pack(stats, False)
            for k in ("verdict", "flips"):
                for name, v in stats[k].items():
                    check(sum(c[k][name] for c in cells) == v, "condition count")
            for k, (lo, m, hi) in totals["effects"].items():
                check(
                    lo <= hi
                    and isclose(
                        m,
                        sum(c["means"][k] for c in cells) / 16,
                        rel_tol=1e-8,
                        abs_tol=1e-8,
                    ),
                    "effect mean",
                )
            totals["cells"] = [pack(c, True) for c in cells]
            if stage in p.READS:
                arms = summary[stage]["events"]
                names = [
                    "native",
                    p.arm(int(h), 1, 0, "all", "all"),
                    p.arm(int(h), 1, 1, "all", "all"),
                ]
                for k in names:
                    check(
                        all(
                            sum(r[stage]["events"][k][n] for r in rows) == t
                            for n, t in arms[k].items()
                        ),
                        "strict answers",
                    )
                totals["answers"] = [arms[k] for k in names]
                for mode in p.MODES:
                    for s in p.GROUPS:
                        recovery = stats["recovery"][mode + "." + s]
                        check(
                            all(
                                sum(c["recovery"][mode + "." + s][key] for c in cells)
                                == value
                                for key, value in recovery.items()
                            ),
                            "restoration",
                        )
            out[stage][h] = totals
    return out


def payload(doc):
    check(
        doc["spec"] == p.spec() and len(doc["summary"]) == 3 and len(doc["rows"]) == 48,
        "design",
    )
    for n, row in enumerate(doc["rows"]):
        i, z = divmod(n, 2)
        b, c, w, q = p.indices(i)
        check(
            (row["row"], row["placement"], row["context"], row["block"])
            == (i, z, c, b + 1)
            and row["code"] == p.CODES[c][z]
            and row["word"] == p.LABELS[w]
            and row["cue"] == ("first", "last")[q],
            "condition order",
        )
    return [
        panel([r for r in doc["rows"] if r["context"] == c], s)
        for c, s in enumerate(doc["summary"])
    ]


def render(root=p.ROOT):
    doc = json.loads((root / "pivot-strait.json").read_bytes())
    template = (root / "pivot-strait.html.in").read_text()
    check(template.count("__DATA__") == 1, "template")
    encoded = json.dumps(payload(doc), separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    return template.replace("__DATA__", encoded)


if __name__ == "__main__":
    full.atomic(p.ROOT / "pivot-strait.html", render())
