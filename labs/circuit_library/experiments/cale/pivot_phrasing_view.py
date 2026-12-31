"""Small offline reader for the evidence behind each lexical comparison."""

import json

from experiments.cale import full
from experiments.cale import pivot_phrasing as p
from experiments.cale import pivot_phrasing_report as r
from experiments.cale.causal_stats import check


def summary(row):
    s = row["live"]
    d = {
        "valid": row["valid"],
        "cells": row["cells"],
        "overlap": s["overlap"],
        "swap": s["events"]["swap"],
        "native": s["events"]["base"],
        "flip": s["events"]["flip"],
        "repair": s["rescue"],
        "strata": s["strata"],
    }
    for stage in p.READS:
        d[stage] = {
            "ci": row[stage]["ci"],
            "gates": row[stage]["gates"],
            "counts": row[stage]["counts"],
        }
    return d


def pack(doc):
    check(
        doc["tails"] == p.TAILS and len(doc["panels"]) == 3 and len(doc["rows"]) == 384,
        "coverage",
    )
    check(doc["lexical"] == r.consistent(doc["panels"]), "word directions")
    out = []
    for c, t in enumerate(doc["panels"]):
        rows = [v for v in doc["rows"] if v["context"] == c]
        panel = {
            "overall": summary(t),
            "frames": [],
            "edges": [],
            "codes": t["code"],
            "cases": [],
        }
        check(
            len(rows) == t["cells"] == 128
            and t["live"]["gates"]
            == r.core.add_fields([a["live"]["gates"] for a in rows]),
            "overall",
        )
        for w in range(16):
            info = []
            for q in range(2):
                v = t["questions"][w][q]
                group = [a for a in rows if a["cue"] == q and a["word"] == w]
                check(
                    len(group) == 4 == v["cells"]
                    and {(a["block"], a["placement"]) for a in group}
                    == {(0, 0), (0, 1), (1, 0), (1, 1)}
                    and sum(a["valid"] for a in group) == v["valid"],
                    "cells",
                )
                for stage in p.READS:
                    s = v[stage]
                    for k, x in s["gates"].items():
                        check(x == sum(a[stage]["gates"][k] for a in group), "gate")
                    for k in (
                        "total",
                        "put.late",
                        "back.late",
                        "D",
                        "overL",
                        "border",
                        "back.late.viaD",
                    ):
                        avg = sum(a[stage]["mean"][k] for a in group) / 4
                        check(abs(avg - s["ci"][k][1]) < 1e-8, "mean")
                check(
                    v["live"]["overlap"]
                    == r.core.add_fields([a["live"]["overlap"] for a in group]),
                    "overlap",
                )
                info.append(summary(v))
            panel["frames"].append(info)
        for q in range(2):
            edges = t["edges"][q]
            check(len(edges) == len(r.ORIENTATIONS), "edges")
            trimmed = []
            for edge, (j, a, b) in zip(edges, r.ORIENTATIONS, strict=True):
                check(
                    (j, a, b) == (edge["slot"], edge["left"], edge["right"]),
                    "edge orientation",
                )
                trimmed.append(
                    {k: edge[k] for k in ("slot", "left", "right", "counts", "ci")}
                )
            panel["edges"].append(trimmed)
        out.append(panel)
    return {
        "panels": out,
        "lexical": doc["lexical"],
        "frames": p.FRAMES,
        "slots": p.templates.SLOTS,
    }


# Diagnostic only. Membership never feeds back into any sign test.
ARMS = {
    "base": "native",
    "swap": r.ID["swap"],
    **{s: r.ID["back_" + s] for s in p.TARGET},
    **{s: p.arm(1, 0, "all", "no_" + s) for s in p.CONTROL},
    "only": "only_back_late",
    "restoreD": "restoreD",
    "rest": "restoreRest",
    "flip": "flip",
    "matchQ": "matchQ",
    "matchL": "matchL",
}


def point(a):
    return {
        "gap": a[0] - a[1],
        "top": int(a[2]),
        "runner": int(a[3]),
        "margin": a[4] - a[5],
        "won": bool(a[0] == a[4] and a[4] > a[5]),
    }


def category(scores):
    if not scores["base"]["won"]:
        return []
    groups = []
    if not scores["swap"]["won"]:
        groups.append("swap")
        pair, single = (scores[k]["won"] for k in ("late", "assistant"))
        if pair != single:
            groups.append("pairOnly" if pair else "only61")
    elif not scores["late"]["won"]:
        groups.append("newLoss")
    if not scores["flip"]["won"]:
        groups.append("flip")
    return groups


def examples(part, jobs, i, z, row):
    b, c, w, q = part.indices(i)
    check(
        (b, c, w, q, z)
        == tuple(row[k] for k in ("block", "context", "word", "cue", "placement")),
        "case address",
    )
    events = []
    for n, (pair, other) in enumerate(zip(part.words(i), part.rival(i), strict=True)):
        word = pair[z]
        k = 2 * (n // 3) + z
        src = jobs[n % 3][i]["live"]
        scores = {name: point(src[key][k]) for name, key in ARMS.items()}
        groups = category(scores)
        if groups:
            target = word[5 * q]
            check(scores["base"]["top"] == ord(target) - 33, "case label")
            events.append(
                {
                    "groups": groups,
                    "stem": b * 96 + n + 1,
                    "word": w,
                    "cue": q,
                    "placement": z,
                    "text": word,
                    "target": target,
                    "rival": other[z],
                    "scores": scores,
                }
            )
    s = row["live"]
    for name, expected in (
        ("swap", s["events"]["swap"]["lost"]),
        ("flip", s["events"]["flip"]["lost"]),
        ("pairOnly", s["overlap"]["pairOnly"]),
        ("only61", s["overlap"]["only61"]),
        ("newLoss", s["rescue"]["late"]["newLoss"]),
    ):
        check(sum(name in e["groups"] for e in events) == expected, "lost case count")
    for site in (*p.TARGET, *p.CONTROL):
        check(
            sum("swap" in e["groups"] and e["scores"][site]["won"] for e in events)
            == s["overlap"][site],
            "rescued case count",
        )
    return events


def inventory(events, kind):
    """Describe repeated losses by stem, original runner and competing token."""
    arm = {"flip": "flip", "newLoss": "late"}.get(kind, "swap")
    rows = [e for e in events if kind in e["groups"]]
    out = {
        "cases": len(rows),
        "stems": len({e["stem"] for e in rows}),
        "tie": 0,
        "rival": 0,
        "middle": 0,
        "outside": 0,
        "runner": 0,
        "ahead": 0,
    }
    for e in rows:
        score = e["scores"][arm]
        check(not score["won"], "lost win")
        out["ahead"] += int(score["gap"] > 0)
        if not score["margin"]:
            out["tie"] += 1
            continue
        winner = score["top"]
        out["runner"] += int(winner == e["scores"]["base"]["runner"])
        if winner == ord(e["rival"]) - 33:
            out["rival"] += 1
        elif winner in {ord(c) - 33 for c in e["text"][1:5]}:
            out["middle"] += 1
        else:
            out["outside"] += 1
    check(
        sum(out[k] for k in ("middle", "outside", "rival", "tie")) == len(rows),
        "winner partition",
    )
    return out


def measured(doc, root=p.ROOT):
    data = pack(doc)
    for j in range(p.SHARDS):
        jobs, meta = r.verify.load(j, root)
        check(meta == doc["sources"][j], "case sources")
        part = p.Shard(j)
        for i in range(p.CELLS):
            _, c, _, _ = part.indices(i)
            for z in range(2):
                row = doc["rows"][96 * j + 2 * i + z]
                data["panels"][c]["cases"].extend(examples(part, jobs, i, z, row))
        del jobs
    for panel in data["panels"]:
        panel["inventory"] = {
            kind: inventory(panel["cases"], kind)
            for kind in ("swap", "flip", "pairOnly", "only61", "newLoss")
        }
    return data


def render(data):
    text = (p.ROOT / "pivot-phrasing.html.in").read_text()
    check(text.count("__DATA__") == 1, "template")
    return text.replace(
        "__DATA__",
        json.dumps(
            data,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).replace("<", "\\u003c"),
    )


if __name__ == "__main__":
    doc = json.loads((p.ROOT / "pivot-phrasing.json").read_bytes())
    full.atomic(p.ROOT / "pivot-phrasing.html", render(measured(doc)))
