"""Render offline counts, quantitative controls and upstream comparisons."""

import json
from collections import Counter

from experiments.cale import pivot_olive as p
from experiments.cale.causal_stats import check


def compact(doc):
    quality = {}
    for name, frame in doc["frames"].items():
        panel, _, _, cue, letter = name.split(".")
        check(letter in panel, "paired target")
        table = quality.setdefault(letter + "." + cue, Counter())
        for path, rec in frame["comparisons"].items():
            table[path] += int(rec["margin"]["valid"])
    check(
        len(quality) == 8 and all(len(v) == 55 for v in quality.values()), "all effects"
    )
    return {
        "quality": quality,
        **{
            k: doc[k]
            for k in (
                "width",
                "mounts",
                "selected",
                "intervals",
                "behavior",
                "repeated",
            )
        },
    }


def build(root=p.ROOT):
    doc = json.loads((root / "pivot-olive.json").read_bytes())
    check(doc["spec"] == p.spec() and doc["count"] == 61056, "report")
    template = (root / "pivot-olive.html.in").read_text()
    check(template.count("__DATA__") == 1, "single embedded report")
    return template.replace(
        "__DATA__",
        json.dumps(compact(doc), allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
