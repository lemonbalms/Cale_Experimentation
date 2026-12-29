"""Post hoc receiver response profiles. No significance tests or new cohorts."""

import json
from collections import Counter

import numpy as np

from experiments.cale import pivot_edge_report as previous
from experiments.cale import pivot_factor_report as current
from experiments.cale.causal_stats import check

ROOT = current.p.ROOT


def patterns(values):
    a = np.asarray(values)
    check(a.shape == (4, 96, 2) and np.isin(a, (0, 1)).all(), "four binary conditions")
    out = []
    for direction in (0, 1):
        labels = ["".join(str(int(v)) for v in row) for row in a[:, :, direction].T]
        counts = Counter(labels)
        out.append(
            {
                "counts": {f"{i:04b}": counts[f"{i:04b}"] for i in range(16)},
                "rows": labels,
            }
        )
    return out


def contrast(x, a, b):
    diff = x[a]["other"] - x[b]["other"]
    return {
        name: (diff == v).sum(0).tolist()
        for name, v in [("first_only", 1), ("second_only", -1), ("same", 0)]
    }


def main(root=ROOT):
    result = {
        "scope": "Exploratory reuse. For each direction, bits are neither, seven tail positions only, eleven list positions only, both. Each bit is a sole opposite-endpoint win. Row order follows original word order. No refit or new significance tests.",
        "cohorts": {},
        "hashes": {},
    }
    for worker, key in ((previous, "edge"), (current, "factor")):
        data, hashes = worker.load(root)
        ref = worker.p.preflight.read(root / f"pivot-{key}.json")
        check(hashes == ref["hashes"], "raw data identity")
        result["hashes"].update(hashes)
        for g, words, x in zip(worker.p.GROUPS, worker.p.panels(), data, strict=True):
            if key == "edge":
                a, b = "add.tail", "block.tail"
                for k, j in ((a, "block.data"), (b, "add.data")):
                    check(
                        all(np.array_equal(v, x[j][m]) for m, v in x[k].items()),
                        "receiver complement",
                    )
            else:
                a, b = "add.tail.LF", "cut.tail.LF"
            cols = ["post19", a, b, "post27"]
            row = {
                "arms": cols,
                "words": words,
                "directions": patterns([x[k]["other"] for k in cols]),
            }
            if key == "factor":
                row["matched"] = {
                    "tail_vs_delimiters": contrast(x, a, "add.seps.LF"),
                    "cut_delimiters_vs_cut_tail": contrast(x, "cut.seps.LF", b),
                }
            result["cohorts"][g] = row
    check(
        len({frozenset(w) for v in result["cohorts"].values() for w in v["words"]})
        == 384,
        "reused list",
    )
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
