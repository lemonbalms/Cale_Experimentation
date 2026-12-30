"""Build an offline channel and term viewer. Exclude all prompt-level evidence."""

import json
from collections import Counter

from experiments.cale import pivot_pear as p
from experiments.cale.causal_stats import check


def compact(report):
    quality = {}
    for key, row in report["frames"].items():
        panel, _, _, cue, group, c = key.split(".")
        check(c in panel, "letter")
        votes = quality.setdefault(f"{c}.{cue}.{group}", Counter())
        for effect, value in row["comparisons"].items():
            votes[effect] += int(value["margin"]["valid"])
    check(
        len(quality) == 16 and all(set(q) == set(p.TESTS) for q in quality.values()),
        "coverage",
    )
    return {
        "valid": quality,
        **{
            k: report[k]
            for k in (
                "repeated",
                "intervals",
                "behavior",
                "robust",
                "weights",
                "coverage",
            )
        },
    }


def build(root=p.ROOT):
    r = json.loads((root / "pivot-pear.json").read_bytes())
    check(r["count"] == 226560 and r["spec"] == p.spec(), "verified inputs")
    src = (root / "pivot-pear.html.in").read_text()
    check(src.count("__DATA__") == 1, "template")
    return src.replace(
        "__DATA__",
        json.dumps(compact(r), allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
