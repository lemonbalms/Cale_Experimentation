"""Build a self-contained explorer for the strict answers and residual interventions."""

import hashlib
import json

from experiments.cale import pivot_strand as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check

STUDIES = {"strand": 7320, "filament": 3480, "spine": 1776, "tandem": 2520}


def build(root=p.ROOT):
    bundle = {}
    for name, count in STUDIES.items():
        d = preflight.read(root / f"pivot-{name}.json")
        check(
            d["count"] == count and len(d["cells"]) == 24 and len(d["frames"]) == 24,
            "coverage",
        )
        for path, value in d["hashes"].items():
            check(
                hashlib.sha256((root / path).read_bytes()).hexdigest() == value,
                "raw source",
            )
        bundle[name] = {}
        for key, cell in d["cells"].items():
            tag, ch = key.rsplit(".", 1)
            last, first = [
                d["frames"][tag + "." + q]["scores"] for q in ("last", "first")
            ]
            sign = 1 if tag[0] == ch else -1
            base = last[p.NATIVE][ch]["diff"]
            arms = {
                arm: [
                    values[ch]["T"],
                    values[ch]["wins"],
                    values[ch]["donor"],
                    first[arm][ch]["wins"],
                    sign * (base - values[ch]["diff"]),
                ]
                for arm, values in last.items()
            }
            pack = {"arms": arms, "verdict": cell["verdict"]}
            if name == "tandem":
                pack["pair"] = cell["pair"]["pass"]
            bundle[name][key] = pack
    check(
        all(s.keys() == bundle["strand"].keys() for s in bundle.values()), "endpoints"
    )
    template = (root / "pivot-strand.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "template")
    return template.replace(
        "@@DATA@@",
        json.dumps(bundle, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
