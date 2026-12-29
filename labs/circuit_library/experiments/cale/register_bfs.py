"""Positive control: a fixed ReLU network for synchronous BFS on four vertices."""

import json
from collections import deque
from pathlib import Path

import numpy as np

N = 4
EDGES = tuple((i, j) for i in range(N) for j in range(N) if i != j)


def program():
    """Inputs to the first affine map are four visited bits and twelve directed edges."""
    n = len(EDGES)
    gate = np.zeros((n, N + n), dtype=int)
    merge = np.zeros((N, N + n), dtype=int)
    merge[:, :N] = np.eye(N, dtype=int)
    for k, (u, v) in enumerate(EDGES):
        gate[k, u] = gate[k, N + k] = 1
        merge[v, N + k] = 1
    eye = np.eye(N, dtype=int)
    return {
        "edges": EDGES,
        "gate": gate.tolist(),
        "b1": [-1] * n,
        "merge": np.vstack((merge, merge)).tolist(),
        "b2": [0] * N + [-1] * N,
        "read": np.hstack((eye, -eye)).tolist(),
    }


def run(net, x, v, *, cut=None):
    """The graph changes with the input. Only cut intervenes on a source-to-gate coefficient."""
    gate, merge, read = (np.array(net[k]) for k in ("gate", "merge", "read"))
    if cut is not None:
        u, _ = EDGES[cut]
        gate[cut, u] = 0
    states = [v]
    for _ in range(N - 1):
        messages = np.maximum(0, np.concatenate((v, x), axis=-1) @ gate.T + net["b1"])
        h = np.maximum(0, np.concatenate((v, messages), axis=-1) @ merge.T + net["b2"])
        v = h @ read.T
        states.append(v)
    return np.stack(states, axis=1)


def oracle(mask, start):
    dist = [N] * N
    dist[start] = 0
    queue = deque([start])
    while queue:
        u = queue.popleft()
        for k, (a, b) in enumerate(EDGES):
            if u == a and mask & (1 << k) and dist[b] == N:
                dist[b] = dist[u] + 1
                queue.append(b)
    return dist


def audit():
    net = program()
    masks = np.repeat(np.arange(1 << len(EDGES)), N)
    sources = np.tile(np.arange(N), 1 << len(EDGES))
    edges = (masks[:, None] >> np.arange(len(EDGES))) & 1
    v = np.eye(N, dtype=int)[sources]
    t = np.arange(N)[None, :, None]
    dist = np.array(
        [oracle(int(mask), int(u)) for mask, u in zip(masks, sources, strict=True)]
    )
    expected = (dist[:, None, :] <= t).astype(int)
    baseline = run(net, edges, v)
    np.testing.assert_array_equal(baseline, expected)
    changed = []
    for k in range(len(EDGES)):
        actual = run(net, edges, v, cut=k)
        adjusted = (masks & ~(1 << k)) * N + sources
        np.testing.assert_array_equal(actual, expected[adjusted])
        changed.append(int((actual != baseline).any(axis=(1, 2)).sum()))
    np.testing.assert_array_equal(run(net, edges, v), expected)
    return {
        "graphs": 1 << len(EDGES),
        "starts": N,
        "cases": len(masks),
        "steps": N - 1,
        "interventions": len(EDGES) * len(masks),
        "altered_traces_by_weight": changed,
        "mismatches": 0,
    }


def render():
    root = Path(__file__).parent
    page = (root / "register_view.html.in").read_text()
    payload = {"program": program(), "audit": audit()}
    return page.replace("__PROGRAM__", json.dumps(payload, separators=(",", ":")))


if __name__ == "__main__":
    print(render(), end="")
