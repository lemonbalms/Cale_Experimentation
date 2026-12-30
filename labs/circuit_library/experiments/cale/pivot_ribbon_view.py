"""Bind the local readout explorer to all three score files and raw hashes."""

import hashlib
import json

from experiments.cale import pivot_ribbon as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    bundle = {}
    for name, count in (("ribbon", 6288), ("iris", 1128), ("beacon", 1296)):
        source = preflight.read(root / f"pivot-{name}.json")
        check(
            len(source["cells"]) == 24
            and len(source["frames"]) == 24
            and source["count"] == count,
            "frame inventory",
        )
        for path, value in source["hashes"].items():
            check(
                hashlib.sha256((root / path).read_bytes()).hexdigest() == value,
                "file provenance",
            )
        data = {}
        for tag, cell in source["cells"].items():
            key, ch = tag.rsplit(".", 1)
            first, last = [
                source["frames"][key + "." + cue]["scores"] for cue in ("first", "last")
            ]
            cells = {
                k: [
                    v[ch]["T"],
                    v[ch]["wins"],
                    first[k][ch]["wins"],
                    v[ch]["diff"] * (1 if tag[0] == ch else -1),
                ]
                for k, v in last.items()
            }
            if name == "ribbon":
                verdict = {
                    "localized": cell["localized"],
                    **{k: v["pass"] for k, v in cell["verdict"].items()},
                }
            elif name == "iris":
                verdict = cell["controlled"]
            else:
                verdict = {
                    k: {
                        **v["passed"],
                        "spared": v["spared"],
                        "score": v["score"],
                        "choice": v["choice"],
                    }
                    for k, v in cell["results"].items()
                }
            data[tag] = {"arms": cells, "verdict": verdict}
        bundle[name] = data
    check(
        all(v.keys() == bundle["ribbon"].keys() for v in bundle.values()),
        "same endpoints",
    )
    template = (root / "pivot-ribbon.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "template")
    return template.replace(
        "@@DATA@@",
        json.dumps(bundle, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
