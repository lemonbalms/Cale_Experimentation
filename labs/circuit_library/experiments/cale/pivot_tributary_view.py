"""Build a portable aggregate viewer without weights, prompts or individual answers."""

import json

from experiments.cale import full
from experiments.cale import pivot_tributary as p
from experiments.cale import pivot_tributary_report as report
from experiments.cale.causal_stats import check


def ranking(selection):
    order = selection["order"]
    score = selection["score"]
    floor = selection["floor"]
    check(
        sorted(order) == list(range(16))
        and len(score) == 4
        and all(len(x) == 16 for x in score)
        and floor == [min(x) for x in zip(*score, strict=True)]
        and order == sorted(order, key=lambda h: (-floor[h], h))
        and selection["groups"]
        == {str(k): [order[:k], order[k : 2 * k]] for k in p.SIZES},
        "ranking",
    )
    return [{"head": h, "floor": floor[h]} for h in order]


def payload(doc):
    check(
        len(doc["rows"]) == 96
        and len(doc["summary"]) == 3
        and doc["selection"]["spec"] == p.spec(),
        "design",
    )
    heads = ranking(doc["selection"])
    cells = []
    for n, row in enumerate(doc["rows"]):
        i, z = divmod(n, 2)
        b, c, w, q = p.indices(i)
        check(
            (row["row"], row["placement"], row["block"], row["context"])
            == (i, z, b + 1, c)
            and row["code"] == p.CODES[c][z]
            and row["word"] == p.LABELS[w]
            and row["cue"] == ("first", "last")[q],
            "label mismatch",
        )
        cell = {
            k: row[k] for k in ("block", "context", "word", "code", "cue", "eligible")
        }
        cell["quarters"] = row["original"]["quarters"]
        cell["outcomes"] = row["original"]["outcomes"]
        for read in p.READS:
            v = row[read]
            details = {}
            for k, rec in v["contrasts"].items():
                details[k] = {
                    **{
                        f: rec[f]
                        for f in ("mean", "peerMean", "maxWithin", "maxBetween")
                    },
                    **{f: rec[f]["negative"]["passed"] for f in p.TESTS},
                }
            events = {
                k: [v["events"][k][f] for f in ("wins", "lost", "gained", "ties")]
                for k in ("native", "whole", *report.audit.KEYS)
            }
            cell[read] = {"events": events, "whole": v["whole"], "effects": details}
        cells.append(cell)
    panels = []
    for c, scopes in enumerate(doc["summary"]):
        rec = {}
        for name, words in report.SCOPES.items():
            indices = [
                j
                for j, cell in enumerate(cells)
                if cell["context"] == c and p.indices(j // 2)[2] in words
            ]
            info = scopes[name]
            n = len(indices)
            check(
                info["n"] == n == 8 * len(words)
                and info["eligible"] == sum(cells[j]["eligible"] for j in indices),
                "scope",
            )
            panel = {k: info[k] for k in ("n", "eligible", "shares", "ci")}
            panel["indices"] = indices
            panel["recovery"] = {}
            for read in p.READS:
                panel[read] = info[read]["verdict"]
                panel["recovery"][read] = info[read]["recovery"]
                for k, t in panel["recovery"][read].items():
                    check(
                        t["lost"] == info[read]["events"]["whole"]["lost"]
                        and all(
                            v
                            == sum(
                                doc["rows"][j][read]["recovery"][k][f] for j in indices
                            )
                            for f, v in t.items()
                        ),
                        "paired totals",
                    )
                for k in report.audit.KEYS:
                    values = [cells[j][read]["effects"][k]["mean"] for j in indices]
                    check(
                        abs(sum(values) / n - info["ci"][read + "." + k][1]) < 1e-7,
                        "mean",
                    )
            rec[name] = panel
        panels.append(rec)
    return {"heads": heads, "cells": cells, "panels": panels}


def render(root=p.ROOT):
    doc = json.loads((root / "pivot-tributary.json").read_bytes())
    template = (root / "pivot-tributary.html.in").read_text()
    check(template.count("__DATA__") == 1, "template")
    encoded = json.dumps(payload(doc), allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return template.replace("__DATA__", encoded)


if __name__ == "__main__":
    full.atomic(p.ROOT / "pivot-tributary.html", render())
