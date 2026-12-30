"""Create an offline, aggregate-only view of the factorial experiment."""

import json
from collections import Counter

from experiments.cale import pivot_plum as p
from experiments.cale.causal_stats import check


def compact(r):
    quality = {}
    for key, row in r["frames"].items():
        panel, _, _, cue, group, c = key.split(".")
        check(c in panel, "prompt")
        votes = quality.setdefault(f"{c}.{cue}.{group}", Counter())
        for effect, value in row["comparisons"].items():
            votes[effect] += int(value["margin"]["valid"])
    check(
        len(quality) == 16 and all(len(v) == 42 for v in quality.values()),
        "all conditions",
    )
    profile = {
        key: {
            mode: {stage: values["15"]["ratio"] for stage, values in table.items()}
            for mode, table in modes.items()
        }
        for key, modes in r["profile"].items()
    }
    return {
        "quality": quality,
        "profile": profile,
        "cuts": p.CUTS,
        **{k: r[k] for k in ("columns", "intervals", "repeated", "behavior")},
    }


def build(root=p.ROOT):
    r = json.loads((root / "pivot-plum.json").read_bytes())
    check(r["count"] == 106496 and r["spec"] == p.spec(), "measured study")
    text = (root / "pivot-plum.html.in").read_text()
    check(text.count("__DATA__") == 1, "template")
    return text.replace(
        "__DATA__",
        json.dumps(compact(r), allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
