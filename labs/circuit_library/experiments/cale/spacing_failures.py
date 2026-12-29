"""Show all letter pairs behind the failed gate, with no refitting or intervention."""

import json

import numpy as np

from experiments.cale import spacing_data as d
from experiments.cale import spacing_plan as p
from experiments.cale.causal_stats import check


def report(root=p.ROOT):
    native = p.preflight.read(root / "spacing-native.json")
    result = {}
    for group, seeds in p.COHORTS.items():
        panels = [d.reference(root, s) for s in seeds]
        rows = panels[0][0] + panels[1][0]
        check(
            panels[0][2] + panels[1][2] == native[group]["references"]
            and not native[group]["pass"],
            "wrong source",
        )
        scores = np.concatenate([a[1] for a in panels]).reshape(*d.SHAPE, 4)
        y = d.labels(rows)
        values = d.strength(scores, y)
        wins = values["win"]
        breakdown = {}
        for side in (0, 1):
            names = np.array([r["order"][:2] for r in rows[4 * side :: 48]])
            for label in sorted(set(names.tolist())):
                ix = names == label
                check(int(ix.sum()) == 32, "pair count")
                tag = np.s_[ix, :, side, 1, 0]
                w = wins[tag]
                check(np.all(y[tag] == "ABCD".index(label[1])), "wrong target")
                breakdown[label] = {
                    "n": 32,
                    "slot": 2,
                    "order": "ascending",
                    "right": (w == y[tag]).sum(0).tolist(),
                    "counts": [np.bincount(x, minlength=5).tolist() for x in w.T],
                    "mean_margin": values["margin"][tag].mean(0).round(9).tolist(),
                }
        check(
            sum(v["right"][4] for k, v in breakdown.items() if k[0] != "A")
            == native[group]["cells"][4][6],
            "misaligned failure",
        )
        result[group] = breakdown
    return {
        "forms": list(p.FORMS),
        "order": ["A", "B", "C", "D", "tie"],
        "scope": "Post hoc after the failed native checks. Different pairs use different lists here. No inference of pair effects from this table.",
        "groups": result,
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
