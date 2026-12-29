"""Does a written direction still lead back to its previous cell after a head edit?"""

import json
import sys
from collections import deque
from itertools import permutations
from pathlib import Path

import numpy as np

from experiments.cale import looped_demo as d
from experiments.cale import looped_edits as e
from experiments.cale import looped_full as f

# In the public checkpoint, heads read down, left, right, up.
ORIGINAL = (3, 2, 1, 0)
PAIRINGS = (ORIGINAL, (1, 0, 3, 2), (2, 3, 0, 1))
IDENTITY = tuple(range(4))


def reply(order):
    """The neighbor queried by head h must point to us in the new coordinates."""
    if sorted(order) != list(IDENTITY):
        raise ValueError("invalid address permutation")
    return tuple(order.index(3 - i) for i in order)


def edit(net, order, reverse):
    reply(order)
    if reverse not in PAIRINGS:
        raise ValueError("invalid return matching")
    q = net["L0.Wq"].reshape(35, 4, 8)[:, list(order)].reshape(35, 32).copy()
    v = net["L0.Wv"].copy()
    cols = 4 + 8 * np.arange(4)
    np.testing.assert_array_equal(v[10:14, cols], np.eye(4)[:, list(ORIGINAL)])
    v[10:14, cols] = np.eye(4)[:, list(reverse)]
    return net | {"L0.Wq": q, "L0.Wv": v}


def step(i, which, n):
    r, c = divmod(i, n)
    a, b = e.ORDER[which]
    if 0 <= r + a < n and 0 <= c + b < n:
        return i + a * n + b
    return None


def distances(grid, n):
    g = grid.index("G")
    result = {g: 0}
    queue = deque([g])
    while queue:
        x = queue.popleft()
        for q in IDENTITY:
            y = step(x, q, n)
            if y is not None and y not in result and grid[y] != "#":
                result[y] = 1 + result[x]
                queue.append(y)
    if grid.index("S") not in result:
        raise ValueError("no route")
    return result


def simulate(grid, n, dist, order, reverse):
    """No neural inference. Predict the path including wrong turns and cycles."""
    z = list(grid)
    i = grid.index("S")
    visited = set()
    while i in dist and dist[i] and i not in visited:
        visited.add(i)
        pointer = next(
            h for h, v in enumerate(order) if dist.get(step(i, v, n)) == dist[i] - 1
        )
        i = step(i, 3 - order[reverse.index(pointer)], n)
        if i is not None and i != grid.index("S") and i != grid.index("G"):
            z[i] = "o"
    return "".join(z)


def inputs(n):
    if n == 3:
        return [
            "".join(d.CHARS[i] for i in row) for row in d.m.cases() if d.m.paths(row)
        ]
    if n != 5:
        raise ValueError("unsupported size")
    rng = np.random.default_rng(41432)
    grids = []
    while len(grids) < 192:
        grid = np.where(rng.random(n * n) < 0.3, "#", " ")
        grid[rng.choice(n * n, 2, replace=False)] = ["S", "G"]
        x = "".join(grid)
        try:
            if d.distance(x, n) >= 4 and x not in grids:
                grids.append(x)
        except ValueError:
            continue
    return grids


def forward(weights, grids, n):
    predictions = []
    for i in range(0, len(grids), 256):
        y, _ = d.solve(weights, grids[i : i + 256], n)
        predictions.extend(y)
    return predictions


def audit(net, n):
    grids = inputs(n)
    dist = [distances(grid, n) for grid in grids]
    original = forward(net, grids, n)
    matrix = []
    for order in permutations(IDENTITY):
        required = reply(order)
        row = {"order": list(order), "return": list(required), "trials": []}
        for reverse in PAIRINGS:
            expected = [
                simulate(x, n, dd, order, reverse)
                for x, dd in zip(grids, dist, strict=True)
            ]
            altered = edit(net, order, reverse)
            actual = forward(altered, grids, n)
            mismatch = [
                i
                for i, (a, b) in enumerate(zip(actual, expected, strict=True))
                if a != b
            ]
            solved = sum(
                f.shortest(x, y, n) for x, y in zip(grids, actual, strict=True)
            )
            diff = sum(a != b for a, b in zip(original, actual, strict=True))
            changes = {
                k: int(np.count_nonzero(altered[k] != net[k]))
                for k in ("L0.Wq", "L0.Wv")
            }
            row["trials"].append(
                {
                    "read": list(reverse),
                    "solved": solved,
                    "expected_solved_all": required == reverse,
                    "different": diff,
                    "errors": len(mismatch),
                    "first": mismatch[:5],
                    "changes": changes,
                }
            )
        matrix.append(row)
        print(
            n,
            order,
            [t["solved"] for t in row["trials"]],
            [t["errors"] for t in row["trials"]],
            file=sys.stderr,
            flush=True,
        )
    restored = forward(edit(net, IDENTITY, ORIGINAL), grids, n)
    if restored != original:
        raise ValueError("restore failed")
    cases = [t for row in matrix for t in row["trials"]]
    return {
        "side": n,
        "items": len(grids),
        "restored": len(restored),
        "matrix": matrix,
        "predicted_all": sum(v["expected_solved_all"] for v in cases),
        "all_correct": sum(v["solved"] == len(grids) for v in cases),
        "classification_errors": sum(
            v["expected_solved_all"] != (v["solved"] == len(grids)) for v in cases
        ),
        "prediction_errors": sum(v["errors"] for v in cases),
    }


if __name__ == "__main__":
    weights = d.m.read(Path(sys.argv[1]))
    print(
        json.dumps(
            {"weights": d.m.SHA256, "tests": [audit(weights, n) for n in (3, 5)]},
            indent=2,
        )
    )
