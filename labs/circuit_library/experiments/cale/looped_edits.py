"""Test the three maze rule edits from LoopedWSP Appendix I on exhaustive small inputs."""

import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

from experiments.cale import looped_maze as m

# Ordered tie-breaking as seen from the cell currently following a pointer.
ORDER = ((1, 0), (0, -1), (0, 1), (-1, 0))
SIZES = {
    "from_start": 4,
    "through_walls": 6,
    "stronger_walls": 6,
    "reverse_priority": 72,
}


def reference(x, rule, side=m.SIZE):
    """Find a shortest path in traversal order, with no network state as input."""
    if len(x) != side**2 or x.count(2) != 1 or x.count(3) != 1:
        raise ValueError("invalid maze")
    if rule not in (*SIZES, "base"):
        raise ValueError("unknown rule")
    a, b = (3, 2) if rule == "from_start" else (2, 3)
    source, target = x.index(a), x.index(b)
    offsets = ORDER[::-1] if rule == "reverse_priority" else ORDER
    queue = deque([source])
    parent = {source: None}
    while queue:
        i = queue.popleft()
        if i == target:
            result = list(x)
            while parent[i] != source:
                i = parent[i]
                result[i] = 4
            return result
        r, c = divmod(i, side)
        for dr, dc in offsets:
            u, v = r + dr, c + dc
            if not (0 <= u < side and 0 <= v < side):
                continue
            j = u * side + v
            if j not in parent and (x[j] or rule == "through_walls"):
                parent[j] = i
                queue.append(j)
    return None


def edit(net, rule):
    key = "emb.char" if rule == "from_start" else "L0.W1"
    old = net[key]
    a = old.copy()
    if rule == "from_start":
        # Keep endpoint identities, exchange just the wave and path seeds.
        a[2:4, [7, 14]] = old[[3, 2]][:, [7, 14]]
    elif rule in ("through_walls", "stronger_walls"):
        # Remove or double the wall penalty in the same six wave gates.
        a[4, :6] *= 0 if rule == "through_walls" else 2
    elif rule == "reverse_priority":
        # In each pointer gate replace vetoes from earlier heads with later ones.
        for head in range(4):
            for phase in range(3):
                pair = 6 + 6 * head + 2 * phase
                for other in range(4):
                    if other == head:
                        continue
                    addr = 15 + 5 * other + (phase - 1) % 3
                    a[addr, pair : pair + 2] = -2 if other > head else 0
    else:
        raise ValueError("unknown rule")
    if np.count_nonzero(old != a) != SIZES[rule]:
        raise ValueError("unexpected number of edited entries")
    return key, a


def predict(net, x):
    return np.vstack(
        [m.run(net, x[i : i + 256], m.STEPS)[1][m.STEPS] for i in range(0, len(x), 256)]
    )


def verify(path):
    net = m.read(path)
    grids = list(m.cases())
    x = np.array(grids)
    valid = [m.paths(row) for row in grids]
    orig = predict(net, x)
    accessible = np.array([bool(v) for v in valid])
    unique = np.array([len(v) == 1 for v in valid])
    tied = accessible & ~unique

    def match(y, rule):
        use = accessible if rule != "through_walls" else np.ones(len(grids), dtype=bool)
        result = [reference(row, rule) for row in grids]
        np.testing.assert_array_equal(use, [r is not None for r in result])
        expected = np.array([r for r in result if r is not None])
        np.testing.assert_array_equal(y[use], expected)
        changed = np.any(orig != y, 1)
        crossed = ((x == 0) & (y == 4)).any(1)
        if rule != "through_walls":
            for i in np.flatnonzero(use):
                if not m.matches(y[i], grids[i], valid[i]):
                    raise ValueError("invalid shortest path")
        else:
            for i in np.flatnonzero(use):
                floor = [q or 1 for q in grids[i]]
                normalized = [int(a) or 1 for a in y[i]]
                if not m.matches(normalized, floor, m.paths(floor)):
                    raise ValueError("invalid free path")
        return {
            "exact": int(use.sum()),
            "unique_changed": int((unique & changed).sum()),
            "tied_changed": int((tied & changed).sum()),
            "crossed_wall_originally_reachable": int((accessible & crossed).sum()),
            "crossed_wall_originally_unreachable": int(
                (~accessible & use & crossed).sum()
            ),
        }

    info = {
        "sha256": m.SHA256,
        "side": m.SIZE,
        "loops": m.STEPS,
        "reachable": int(accessible.sum()),
        "unique": int(unique.sum()),
        "tied": int(tied.sum()),
        "base": match(orig, "base"),
        "edits": {},
    }
    for rule, n in SIZES.items():
        key, alt = edit(net, rule)
        coords = np.nonzero(alt != net[key])
        edited = net | {key: alt}
        y = predict(edited, x)
        data = match(y, rule)
        data["entries"] = [
            [int(j), int(k), float(net[key][j, k]), float(alt[j, k])]
            for j, k in zip(*coords, strict=True)
        ]
        data["key"] = key
        data["n"] = n
        data["norm"] = float(np.linalg.norm(alt - net[key]))
        alt[coords] = net[key][coords]
        np.testing.assert_array_equal(alt, net[key])
        np.testing.assert_array_equal(predict(edited, x), orig)
        data["restored"] = len(grids)
        info["edits"][rule] = data
    return info


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2, allow_nan=False))
