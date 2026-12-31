"""Build a self-contained Korean explorer of two distinct causal experiments."""

import json
from pathlib import Path

from experiments.cale import pivot_readstage_view as stages
from experiments.cale import pivot_writebridge_view as bridge
from experiments.cale.causal_stats import check

ROOT = Path(__file__).resolve().parent


def compact(a, b):
    flow = []
    for i, part in enumerate(a["parts"], 1):
        for bg in ("n", "f"):
            row = part[bg]
            ch = row["choices"]
            for w, label in bridge.WAYS.items():

                def case(k, block=row, way=w, choices=ch):
                    h = choices["rows"][way][k]
                    vals = []
                    for rival in ("near", "far"):
                        v = block["metrics"][rival]
                        vals.append(
                            [v[way]["scores"][k]["value"], v["swapped"][k]["value"]]
                        )
                    return [
                        *vals,
                        h["matched"][0],
                        h["added"][0],
                        h["ties"][0],
                        choices["mutual"][k]["matched"][0],
                    ]

                flow.append(
                    [
                        f"문맥 {i} · {bg.upper()} · {label}",
                        ch["moves"][0],
                        [case(f"m{n}") for n in range(32)],
                        [case(k) for k in ("rot1", "rot3", "rot7")],
                    ]
                )
    reads = []
    for lang, label in stages.LANG.items():
        d = b["results"][lang]
        c = d["choices"]
        for rule, name in stages.RULE.items():
            sites = []
            for site, title in stages.SITE.items():
                h = stages.summary(d, rule, site)
                z = h["pred"]
                decision = z.get("strict", z.get("forecast"))
                sites.append(
                    [
                        title,
                        *decision[1:],
                        z["mae"],
                        z.get("hiddenExact"),
                        z.get("allMismatch", [None])[0],
                        *h["score"],
                        h["pass"],
                    ]
                )
            reads.append([label, name, c["eligible"], c["cases"][0], sites])
    return [flow, reads]


def render(a, b, template):
    check(template.count("__REPORT__") == 1, "template")
    data = json.dumps(
        compact(a, b), allow_nan=False, ensure_ascii=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    return template.replace("__REPORT__", data)


if __name__ == "__main__":
    inputs = [
        json.loads((ROOT / f"pivot-{tag}.json").read_bytes())
        for tag in ("writebridge", "readstage")
    ]
    dest = ROOT / "pivot-readstage-compare.html"
    dest.write_text(render(*inputs, dest.with_suffix(".html.in").read_text()))
