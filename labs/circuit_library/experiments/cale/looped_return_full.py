"""Predict the changed Maze-Hard paths before running the edited checkpoint."""

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.cale import looped_return as r

ORDER = (0, 1, 3, 2)
ARMS = {
    "address": (ORDER, r.ORIGINAL),
    "wrong_return": (ORDER, r.PAIRINGS[1]),
    "repair": (ORDER, r.reply(ORDER)),
    "restore": (r.IDENTITY, r.ORIGINAL),
}


def digest(rows):
    return hashlib.sha256("".join(rows).encode()).hexdigest()


def make(root):
    questions, _ = r.f.records(root)
    distances = [r.distances(q, 30) for q in questions]
    result = {}
    for k, (order, reverse) in ARMS.items():
        full = [
            r.simulate(x, 30, dist, order, reverse)
            for x, dist in zip(questions, distances, strict=True)
        ]
        result[k] = {
            "predicted": digest(full),
            "correct": sum(
                r.f.shortest(q, a, 30) for q, a in zip(questions, full, strict=True)
            ),
        }
    return {"source": r.f.SOURCE, "weights": r.d.m.SHA256, "arms": result}


def run(root, key):
    questions, labels = r.f.records(root)
    net = r.d.m.read(root / "maze.npz")
    order, reverse = ARMS[key]
    w = r.edit(net, order, reverse)
    predicted = [
        r.simulate(x, 30, r.distances(x, 30), order, reverse) for x in questions
    ]
    result = []
    when = []
    for i in range(0, len(questions), 50):
        y, t = r.d.solve(w, questions[i : i + 50], 30)
        result.extend(y)
        when.extend(t)
        if (i + 50) % 250 == 0:
            print(key, i + 50, file=sys.stderr, flush=True)
    changed = [i for i, (a, b) in enumerate(zip(result, labels, strict=True)) if a != b]
    return {
        "observed": digest(result),
        "correct": sum(
            r.f.shortest(q, a, 30) for q, a in zip(questions, result, strict=True)
        ),
        "first_fixed": [min(when), max(when)],
        "unlike_reference": len(changed),
        "changed": changed if len(changed) < 250 else None,
        "errors": [
            i for i, (a, b) in enumerate(zip(result, predicted, strict=True)) if a != b
        ],
        "order": list(order),
        "return": list(reverse),
        "matrices": {
            k: {
                "entries": int(np.count_nonzero(w[k] - net[k])),
                "squared_norm": float(np.square(w[k] - net[k]).sum()),
            }
            for k in ("L0.Wq", "L0.Wv")
        },
        "example": result[0],
    }


def audit(root):
    locked = json.loads(
        Path(__file__).with_name("looped-return-predictions.json").read_text()
    )
    if locked != make(root):
        raise ValueError("predictions changed")
    with ProcessPoolExecutor(max_workers=2) as pool:
        runs = {k: pool.submit(run, root, k) for k in ARMS}
        results = {k: v.result() for k, v in runs.items()}
    return {"n": 1000, "example": r.f.records(root)[0][0], "results": results}


if __name__ == "__main__":
    task = make if sys.argv[1] == "forecast" else audit
    print(json.dumps(task(Path(sys.argv[2])), indent=2))
