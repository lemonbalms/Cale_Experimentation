"""Post hoc item overlap. Equal recovery counts need not mean the same answers."""

import argparse
import hashlib
import json
from collections import Counter

import numpy as np

from experiments.cale import pivot_alphabet as w
from experiments.cale import pivot_newline as p
from experiments.cale.causal_stats import check


def win(scores):
    x = np.asarray(scores)
    check(x.ndim == 2 and x.shape[1] == 8 and np.isfinite(x).all(), "scores")
    return (x[:, 0] == x[:, 4]) & (x[:, 4] > x[:, 5])


def masks(y, operator=None):
    native = win(y["native"])
    lost = native & ~win(y[p.arm(7, 1, 0, "all", "all")])
    events = {"lost": lost}
    for s in ("user", "assistant", "late", "early", "markers"):
        events[s] = lost & win(y[p.arm(7, 1, 0, "all", "no_" + s)])
    a, b = events["assistant"], events["late"]
    events.update(only61=a & ~b, onlyPair=b & ~a, common=a & b)
    if operator is not None:
        check(
            all(np.array_equal(operator[key], y[key]) for key in w.NAMES[:16]),
            "unpaired arms",
        )
        for e in w.STATES:
            x = win(operator[w.arm(e, 0, "none", "none")])
            swap = win(operator[w.arm(e, 1, "all", "all")])
            undo = win(operator[w.arm(e, 1, "all", "no_late")])
            events[e + ".failNative"] = b & ~x
            events[e + ".neverLost"] = b & x & swap
            events[e + ".rescued"] = b & x & ~swap & undo
            events[e + ".stillLost"] = b & x & ~swap & ~undo
    return events


def load(root, study, meta, j):
    name = f"trace-{j}.json"
    raw = (root / f"pivot-{study}" / name).read_bytes()
    check(hashlib.sha256(raw).hexdigest() == meta["hashes"][name], "source digest")
    trace = json.loads(raw)
    check(
        trace["spec"] == meta["spec"]
        and trace["job"] == j
        and len(trace["rows"]) == p.CELLS,
        "trace",
    )
    return trace["rows"]


def run(root=p.ROOT, operators=False):
    parent = json.loads((root / "pivot-newline.json").read_bytes())
    if operators:
        other = json.loads((root / "pivot-alphabet.json").read_bytes())
        check(other["parent"] == parent["hashes"], "shared items")
    counts = [Counter() for _ in p.PANELS]
    unique = [set() for _ in p.PANELS]
    layouts = [Counter() for _ in p.PANELS]
    for j in range(3):
        rows = load(root, 664, parent, j)
        weights = load(root, 670, other, j) if operators else None
        for i, row in enumerate(rows):
            block, c, frame, q = p.indices(i)
            events = masks(row["live"], weights[i]["live"] if operators else None)
            counts[c].update({k: int(v.sum()) for k, v in events.items()})
            layouts[c][p.LABELS[frame] + "." + ("first", "last")[q]] += int(
                events["lost"].sum()
            )
            unique[c].update(
                int(96 * block + 3 * (x // 2) + j)
                for x in np.flatnonzero(events["lost"])
            )
    for c, count in enumerate(counts):
        ref = parent["summary"][c]["live"]["7"]["recovery"]
        check(
            all(
                count[s] == ref["value." + s]["back"]
                for s in ("late", "assistant", "user", "early", "markers")
            )
            and count["lost"] == ref["value.late"]["lost"],
            "same answers",
        )
        if operators:
            check(
                all(
                    sum(
                        count[e + "." + s]
                        for s in ("failNative", "neverLost", "rescued", "stillLost")
                    )
                    == count["late"]
                    for e in w.STATES
                ),
                "partition",
            )
    return {
        "panels": [
            {"items": v, "stems": len(unique[c]), "lossLayout": layouts[c]}
            for c, v in enumerate(counts)
        ],
        "distinctUnequalLossStems": len(unique[0] | unique[2]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--operators", action="store_true")
    print(
        json.dumps(
            run(operators=parser.parse_args().operators),
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
    )
