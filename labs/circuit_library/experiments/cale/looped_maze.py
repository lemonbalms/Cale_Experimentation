"""Independent small-grid sanity check for the public LoopedWSP maze weights.

Run with an unmodified weights/networks/maze.npz, never with pickled weights.
This uses only NumPy. It does not run third-party scripts or modify the file.
"""

import hashlib
import io
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

SHA256 = "0655b9a5209c52ade6b287ce3051fa0e8de076741c5f4e7cfdd53961319c77ae"
SIZE = 3
N = SIZE**2
STEPS = 2 * N


def read(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("unexpected maze weights")
    result = {}
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        for name in archive.files:
            if not name.endswith(".shape"):
                continue
            k = name.removesuffix(".shape")
            w = np.zeros(tuple(archive[name]), dtype=np.float64)
            w.flat[archive[k + ".idx"].astype(int)] = archive[k + ".val"]
            result[k] = w
    return result


def neighbors(u):
    r, c = divmod(u, SIZE)
    for v in range(N):
        if abs(v // SIZE - r) + abs(v % SIZE - c) == 1:
            yield v


def paths(grid):
    """All shortest path masks. The network may break a tie either way."""
    start, goal = grid.index(2), grid.index(3)
    queue = deque([(start, 0, 0)])
    dist = {start: 0}
    found = set()
    while queue:
        u, d, mask = queue.popleft()
        if u == goal:
            found.add(mask)
            continue
        for v in neighbors(u):
            if grid[v] and dist.get(v, N) >= d + 1:
                dist[v] = d + 1
                queue.append((v, d + 1, mask if v == goal else mask | (1 << v)))
    return found


def cases():
    for s in range(N):
        for g in range(N):
            if s == g:
                continue
            for code in range(1 << (N - 2)):
                x = [0] * N
                x[s], x[g] = 2, 3
                for i in range(N):
                    if i not in (s, g):
                        x[i] = code & 1
                        code >>= 1
                yield x


def matrix(q, k):
    score = q @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
    z = np.exp(score - score.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


def heads(x):
    return x.reshape(len(x), N, 4, 8).transpose(0, 2, 1, 3)


def run(w, inputs, steps):
    ids = np.arange(N)
    position = w["emb.row"][ids // SIZE] + w["emb.col"][ids % SIZE]
    h = position + w["emb.char"][inputs]
    if np.any(w["L0.Wq"][4:]) or np.any(w["L0.Wk"][4:]):
        raise ValueError("dynamic address")
    anchor = h[:1, :, :4].copy()
    a = matrix(heads(h[:1] @ w["L0.Wq"]), heads(h[:1] @ w["L0.Wk"]))
    trace = {}
    for t in range(1, steps + 1):
        if not (h[:, :, :4] == anchor).all():
            raise ValueError("address changed")
        msg = (
            (a @ heads(h @ w["L0.Wv"]))
            .transpose(0, 2, 1, 3)
            .reshape(len(inputs), N, 32)
        )
        mid = h + msg @ w["L0.Wo"]
        h = mid + np.maximum(0, mid @ w["L0.W1"] + w["L0.b1"]) @ w["L0.W2"] + w["L0.b2"]
        if t in (STEPS, 2 * STEPS, 4 * STEPS):
            trace[t] = (h @ w["out.W"] + w["out.b"]).argmax(-1)
    return a[0, :, N // 2, :].argmax(-1).tolist(), trace


def matches(output, grid, valid):
    if any(a != b and (a, b) != (4, 1) for a, b in zip(output, grid, strict=True)):
        return False
    return sum((1 << i) for i, v in enumerate(output) if v == 4) in valid


def check(path):
    w = read(path)
    items = [(x, q) for x in cases() if (q := paths(x))]
    counts = {k: 0 for k in ("original", "twice", "fourfold")}
    edits = [{"correct": 0, "lost": 0, "changed": 0} for _ in range(4)]
    times = {}
    for x, options in items:
        n = next(iter(options)).bit_count() + 1
        times[n] = times.get(n, 0) + 1
    original = w["L0.Wo"].copy()
    for i in range(0, len(items), 256):
        batch = items[i : i + 256]
        inputs = np.array([x for x, _ in batch])

        def correct(y, batch=batch):
            return np.array(
                [
                    matches(row, x, valid)
                    for row, (x, valid) in zip(y, batch, strict=True)
                ]
            )

        targets, out = run(w, inputs, 4 * STEPS)
        first = out[STEPS]
        ok = correct(first)
        for label, t in zip(
            ("original", "twice", "fourfold"),
            (STEPS, STEPS * 2, STEPS * 4),
            strict=True,
        ):
            counts[label] += int(correct(out[t]).sum())
            np.testing.assert_array_equal(first, out[t])
        mod = original.copy()
        for head, data in enumerate(edits):
            mod[head * 8 : head * 8 + 8] = 0
            altered = run(w | {"L0.Wo": mod}, inputs, STEPS)[1][STEPS]
            valid = correct(altered)
            data["correct"] += int(valid.sum())
            data["lost"] += int((ok & ~valid).sum())
            data["changed"] += int((first != altered).any(-1).sum())
            mod[head * 8 : head * 8 + 8] = original[head * 8 : head * 8 + 8]
            np.testing.assert_array_equal(mod, original)
            restore = run(w | {"L0.Wo": mod}, inputs, STEPS)[1][STEPS]
            np.testing.assert_array_equal(first, restore)
            data["restored"] = data.get("restored", 0) + int(correct(restore).sum())
    return {
        "sha256": SHA256,
        "weights": int(sum(v.size for v in w.values())),
        "nonzero": int(sum(np.count_nonzero(v) for v in w.values())),
        "size": SIZE,
        "grids": sum(1 for _ in cases()),
        "reachable": len(items),
        "path_edges": {str(k): v for k, v in sorted(times.items())},
        "unique_shortest": sum(len(q) == 1 for _, q in items),
        "loops": STEPS,
        "output_counts": counts,
        "center_reads": targets,
        "drop_by_head": edits,
    }


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
