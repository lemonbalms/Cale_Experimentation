"""Offline view of the per-letter scores, four streams and edited decoder."""

import hashlib
import json

from experiments.cale import pivot_aspen as p
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    a = json.loads((root / "pivot-aspen.json").read_bytes())
    check(
        a["spec"] == p.spec() and a["count"] == 12528 and len(a["frames"]) == 12,
        "verified analysis",
    )
    for name, h in a["hashes"].items():
        check(
            hashlib.sha256((root / name).read_bytes()).hexdigest() == h,
            "verified inputs",
        )
    output = {}
    for key, f in a["frames"].items():
        group = key.split(".")[0]
        panel = p.PANELS[p.GROUPS.index(group)]
        for j, truth in enumerate(panel):
            ending = truth + ("*" if group == "AC_BD" else "")
            col = {
                "truth": ending,
                "phrase": key.split(".", 1)[1],
                "original": f["movements"][p.NATIVE]["arms"]["base"]["C"][j],
                "retained": {
                    k: f["decoder"]["native"][k]["correct"][0][j]
                    for k in ("A", "C", "joint")
                },
            }
            for mode in p.SCENARIOS:
                start, end = ("drop", "base") if mode == "natural" else ("pos", "neg")
                result = {"pairs": {}}
                for k, v in f["movements"].items():
                    if k == p.NATIVE or k == "bd":
                        continue
                    donor = chr(
                        65
                        + (
                            (ord(truth) - 65)
                            ^ {"core": 2, "parallel": 1, "cross": 3}[k]
                        )
                    )
                    delta = v[mode]
                    result["pairs"][donor] = [
                        delta["letters"][j][:4],
                        delta["oriented"][j][2],
                        v["arms"][start]["C"][j],
                        v["arms"][end]["C"][j],
                    ]
                main = f["movements"]["core"][mode]
                result["centered"] = main["centered"][j]
                result["qual"] = [v[j] for v in main["qualified"].values()]
                for method, z in f["transmission"][mode].items():
                    result[method] = {
                        "values": {
                            name: v["value"][j] for name, v in z["effects"].items()
                        },
                        "risk": z["from_alt"][j],
                        "recovery": z["restored"][j][-1],
                    }
                for name, tag in (
                    ("live", mode),
                    ("direct", "direct" if mode == "natural" else "fixed_direct"),
                ):
                    z = f["decoder"]["effects"][tag]
                    result[name] = {
                        "changes": {k: y[j] for k, y in z["values"].items()},
                        "qual": [y[j] for y in z["qualified"].values()],
                    }
                col[mode] = result
            output[ending + "." + col["phrase"]] = col
    template = (root / "pivot-aspen.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "template")
    return template.replace(
        "@@DATA@@",
        json.dumps(output, allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
