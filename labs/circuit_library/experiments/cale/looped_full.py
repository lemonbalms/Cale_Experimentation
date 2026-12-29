"""Replay the public Maze-Hard test split, scoring grid equality and path validity separately."""

import csv
import hashlib
import json
import sys
from pathlib import Path

from experiments.cale import looped_demo as d

SOURCE = "5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62"


def shortest(question, answer, side):
    if len(question) != side * side or len(answer) != len(question):
        return False
    if any(
        b != a and (a, b) != (" ", "o") for a, b in zip(question, answer, strict=True)
    ):
        return False
    dist = d.distance(question, side)
    if answer.count("o") != dist - 1:
        return False
    try:
        return d.distance(answer.replace(" ", "#"), side) == dist
    except ValueError:
        return False


def records(root):
    path = root / "test.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("unexpected test file")
    with path.open(newline="") as f:
        data = list(csv.DictReader(f))
    q = [x["question"] for x in data]
    answer = [x["answer"] for x in data]
    if len(data) != 1000 or (q[:50], answer[:50]) != d.examples(root / "maze_tests.js"):
        raise ValueError("different demo data")
    if not all(
        len(x) == 900 and x.count("S") == x.count("G") == 1 and set(x) <= set("# SG")
        for x in q
    ):
        raise ValueError("nonstandard input")
    return q, answer


def audit(root):
    net = d.m.read(root / "maze.npz")
    q, labels = records(root)
    fixed = []
    predicted = []
    for i in range(0, 1000, 50):
        y, z = d.solve(net, q[i : i + 50], 30)
        fixed.extend(z)
        predicted.extend(y)
        print("predicted", len(predicted), file=sys.stderr, flush=True)
    exact = [i for i in range(1000) if predicted[i] != labels[i]]
    failed = [i for i in range(1000) if not shortest(q[i], predicted[i], 30)]
    lengths = [d.distance(x, 30) for x in q]
    return {
        "dataset_sha256": SOURCE,
        "weights_sha256": d.m.SHA256,
        "cases": len(q),
        "distinct": len(set(q)),
        "shortest": 1000 - len(failed),
        "invalid_indices": failed,
        "exact": 1000 - len(exact),
        "different_indices": exact,
        "distance_range": [min(lengths), max(lengths)],
        "unchanged": sum(t > 0 for t in fixed),
        "first_fixed_loop": fixed,
        "outputs_sha256": hashlib.sha256("".join(predicted).encode()).hexdigest(),
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
