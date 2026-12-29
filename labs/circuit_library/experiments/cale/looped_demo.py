"""Replay the public 30x30 Maze-Hard examples with NumPy and the published block."""

import hashlib
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

from experiments.cale import looped_maze as m

CHARS = "# SGo"


def examples(path):
    # Parse the static literal. Never execute JavaScript from the repository.
    text = path.read_text().strip()
    if (
        hashlib.sha256((text + "\n").encode()).hexdigest()
        != "807a28e59323cca73913cf608a70ca8cab2c71af8b5ca90f3928729e548da2b4"
    ):
        raise ValueError("unexpected demo set")
    records = json.loads(text.split("window.MAZE_TESTS = ", 1)[1].removesuffix(";"))
    if len(records) != 50 or len({r["q"] for r in records}) != 50:
        raise ValueError("invalid demo count")
    return [r["q"] for r in records], [r["a"] for r in records]


def distance(grid, side):
    start = grid.index("S")
    seen = {start}
    queue = deque([(start, 0)])
    while queue:
        v, d = queue.popleft()
        if grid[v] == "G":
            return d
        for k in (v - 1, v + 1, v - side, v + side):
            if (
                0 <= k < len(grid)
                and k not in seen
                and grid[k] != "#"
                and abs(k % side - v % side) <= 1
            ):
                seen.add(k)
                queue.append((k, d + 1))
    raise ValueError("unreachable")


def final_state(w, questions, side):
    n = side * side
    batch = len(questions)
    ids = np.arange(n)
    position = w["emb.row"][ids // side] + w["emb.col"][ids % side]
    h = (
        position
        + w["emb.char"][np.array([[CHARS.index(c) for c in q] for q in questions])]
    )
    anchor = h[:1, :, :4].copy()
    if np.any(w["L0.Wq"][4:]) or np.any(w["L0.Wk"][4:]):
        raise ValueError("addresses depend on state")

    def split(x):
        return (h[0] @ x).reshape(n, 4, 8).transpose(1, 0, 2)

    # Reuse complete attention matrices because the address fields stay constant.
    a = m.matrix(split(w["L0.Wq"]), split(w["L0.Wk"]))
    value, write = w["L0.Wv"], w["L0.Wo"]
    keep = np.flatnonzero(value.any(axis=0))
    np.testing.assert_array_equal(keep, np.arange(32).reshape(4, 8)[:, :5].reshape(-1))
    v = value[:, keep]
    o = write[keep]
    fixed = np.zeros(batch, dtype=int)
    for t in range(1, 2 * n + 1):
        if not (h[:, :, :4] == anchor).all():
            raise ValueError("changed address")
        payload = (
            (h @ v).reshape(batch, n, 4, 5).transpose(2, 1, 0, 3).reshape(4, n, -1)
        )
        msg = (
            (a @ payload)
            .reshape(4, n, batch, 5)
            .transpose(2, 1, 0, 3)
            .reshape(batch, n, 20)
        )
        x = h + msg @ o
        z = x + np.maximum(0, x @ w["L0.W1"] + w["L0.b1"]) @ w["L0.W2"] + w["L0.b2"]
        fixed[(fixed == 0) & (z == h).all((1, 2))] = t
        h = z
        if fixed.all():
            break
    return h, fixed.tolist()


def solve(w, questions, side):
    h, fixed = final_state(w, questions, side)
    out = (h @ w["out.W"] + w["out.b"]).argmax(-1)
    return ["".join(CHARS[k] for k in row) for row in out], fixed


def check(weights, demo):
    w = m.read(weights)
    q, labels = examples(demo)
    result, when = solve(w, q, 30)
    distances = [distance(x, 30) for x in q]
    exact = [x == y for x, y in zip(result, labels, strict=True)]
    return {
        "weights": m.SHA256,
        "rows": len(q),
        "exact": sum(exact),
        "fixed": sum(x > 0 for x in when),
        "distance_range": [min(distances), max(distances)],
        "first_fixed_loop": when,
        "match": exact,
    }


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
