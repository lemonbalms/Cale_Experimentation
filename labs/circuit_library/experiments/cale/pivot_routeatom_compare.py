"""Build a local interactive report containing aggregates only."""

import json

from experiments.cale import pivot_routeatom_view as v
from experiments.cale.causal_stats import check

p, r = v.p, v.r


def pack(doc):
    check(doc["tests"] == 939 and set(doc["results"]) == set(v.LANG), "experiment")
    packed = {}
    for lang, title in v.LANG.items():
        q = doc["results"][lang]
        e = q["lesions"]
        check(
            sum(a[0] for a in e["union"].values()) == q["A"][0],
            "nonoverlapping rescues",
        )
        cases = []
        for k in p.PREDICT:
            y = q["predictions"][k]
            cases.append(
                [
                    v.DISPLAY[k],
                    *y["A"][1:],
                    y["wrong"][0],
                    y["tieChanges"][0],
                    y["wrongAll"][0],
                ]
            )
        cuts = []
        for k in ("h2", "h3", "p2", *(k for k in p.PAIRS if k != "p2")):
            a = e["cuts"][k]
            label = k[1:] if k.startswith("h") else k[1:] + "·" + str(1 + int(k[1:]))
            cuts.append(
                [
                    label,
                    a["rescues"][0],
                    a["loss"][0],
                    a["extra"][0],
                    a["remaining"][0],
                    v.span([m["D"][k]["value"] for m in v.metrics(q)]),
                ]
            )
        routes = []
        for k, label in v.LABELS.items():
            g = q["groups"][k]
            routes.append(
                [label, g["rows"][0], *[g["routes"][s]["mae"] for s in r.ROUTES[:4]]]
            )
        slots = []
        for s in p.SLOTS:
            a = q["slots"][s]
            n = a["active"][0]
            slots.append(
                [
                    n,
                    *[
                        [
                            a[k]["shift"] / n if n else None,
                            a[k]["changes"][0],
                            a[k]["ties"][0],
                        ]
                        for k in ("one", "omit")
                    ],
                ]
            )
        packed[lang] = {
            "title": title,
            "n": q["correct"][0],
            "events": q["A"],
            "cases": cases,
            "cuts": cuts,
            "parts": [e["union"][format(j, "03b")][0] for j in range(8)],
            "routes": routes,
            "slots": slots,
            "eligible": q["eligible"],
            "support": [
                sum(m["superposition"]["eligible"] for m in v.metrics(q)),
                v.passes(q, "one"),
                v.passes(q, "omit"),
            ],
            "paired": [
                v.passes(q, key)
                for key in ("member>order@heads.mix", "member>order@15")
            ],
        }
    return packed


def render(doc):
    html = (p.ROOT / "pivot-routeatom-compare.html.in").read_text()
    check(html.count("__DATA__") == 1, "template placeholder")
    content = json.dumps(
        pack(doc), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return html.replace("__DATA__", content.replace("<", r"\u003c"))


if __name__ == "__main__":
    doc = json.loads((p.ROOT / "pivot-routeatom.json").read_bytes())
    (p.ROOT / "pivot-routeatom-compare.html").write_text(render(doc))
