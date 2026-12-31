"""Produce an offline view of aggregate factorial contrasts only."""

import json
from math import isclose

from experiments.cale import pivot_rooibos as p
from experiments.cale.causal_stats import check


def frame(row):
    delta = row["delta"]
    check(set(delta) == {"p0", *p.SCORES}, "vertices")
    for name, (hi, lo) in p.PAIRS.items():
        check(
            all(
                isclose(a - b, c, abs_tol=1e-12, rel_tol=0)
                for a, b, c in zip(
                    delta[hi], delta[lo], row["means"][name], strict=True
                )
            ),
            "path closure",
        )
    for k, values in delta.items():
        a = row["matrix"][k]
        check(sum(map(sum, a)) == 96 and sum(a[0]) == sum(row["wins"]), "matrix sum")
        check(
            abs(values[3] * 96 - (a[1][0] + a[2][0] - a[0][1] - a[0][2])) < 1e-10,
            "strict change",
        )
    return {
        "n": sum(row["wins"]),
        "paired": row["paired"],
        "gap": {k: v[0] for k, v in row["means"].items()},
        "edits": {k: t["contrasts"][0][0] for k, t in row["weights"].items()},
    }


def verdicts(d, context):
    verdict = d["passing"][context]
    count = {}
    for key in (*p.PAIRS, *p.WEIGHT_TESTS):
        matching = []
        for name, t in d["trials"].items():
            if name.split(".")[1] != context:
                continue
            for z in "01":
                v = [
                    v
                    for tag, v in t["verdict"].items()
                    if tag.startswith(z + "_") and tag.split(".", 1)[1] == key + ".gap"
                ]
                check(
                    len(v)
                    == (
                        1
                        if key in p.WEIGHT_TESTS
                        else (
                            3
                            if key in p.NEIGHBORS or key in [m + "14" for m in p.MATCH]
                            else 2
                        )
                    ),
                    "controls",
                )
                matching.append(all(x == -1 for x in v))
        count[key] = sum(matching)
        check(
            len(matching) == 32
            and (count[key] == 32) == (verdict["votes"][key + ".gap"] == -1),
            "vote",
        )
    return {k: verdict[k] for k in ["serial", "strong", "weights", "stream"]} | {
        "count": count
    }


def build(d, cases, root=p.ROOT):
    check(
        d["spec"] == json.loads((root / "pivot-rooibos-inputs.json").read_bytes())
        and d["tails"] == p.TAILS
        and len(d["frames"]) == 48,
        "design",
    )
    results = {}
    for context in p.CONTEXTS:
        results[context] = {"replicated": cases[context]["replicated"]}
        for panel, blocks in (("1", (1, 2)), ("2", (3, 4)), ("all", (1, 2, 3, 4))):
            part = cases[context][panel]
            rows = [
                r
                for k, pair in d["frames"].items()
                if k.split(".")[1] == context and int(k[0]) in blocks
                for r in pair.values()
            ]
            for level, keys in (
                ("37", ("p7", "p23", "p14")),
                ("36", ("u31", "putcarry23", "putcarry14")),
                ("35", ("u1", "putinput23", "putinput14")),
            ):
                info = part["layers"][level]
                for tag, key in zip(("changed", "14", "23"), keys, strict=True):
                    check(
                        sum(sum(a[0] for a in f["matrix"][key]) for f in rows)
                        == info["transitions"][tag]["wins"],
                        "wins",
                    )
                check(
                    info["totals"]["inputs"] == len(rows) * 96
                    and info["totals"]["losses"]
                    == sum(
                        value
                        for tag, value in part["loss_sets"].items()
                        if level in tag.split("+")
                    ),
                    "losses",
                )
            results[context][panel] = {
                "layers": part["layers"],
                "loss_sets": part["loss_sets"],
                "gap": {k: g["mean"] for k, g in part["gap"].items()},
            }
    data = json.dumps(
        {
            "frames": {
                k: [frame(pair[z]) for z in "01"] for k, pair in d["frames"].items()
            },
            "cases": results,
            "passing": {c: verdicts(d, c) for c in p.CONTEXTS},
        },
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    template = (root / "pivot-rooibos.html.in").read_text()
    check(template.count("__DATA__") == 1 and "<" not in data, "offline")
    return template.replace("__DATA__", data)


if __name__ == "__main__":
    print(
        build(
            json.loads((p.ROOT / "pivot-rooibos.json").read_bytes()),
            json.loads((p.ROOT / "pivot-621/cases.json").read_bytes()),
        ),
        end="",
    )
