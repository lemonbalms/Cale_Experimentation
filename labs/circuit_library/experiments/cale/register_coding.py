"""Two weight programs for the same four-node BFS, with different state bases."""

import json
from pathlib import Path

import numpy as np

from experiments.cale import register_bfs as bfs

Q = (
    np.array(
        [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=float
    )
    / 2
)


def compile_program(q):
    np.testing.assert_array_equal(q.T @ q, np.eye(4))
    source = bfs.program()
    net = {"init": q, "decode": q.T, "read": q @ source["read"]}
    for key in ("gate", "merge"):
        w = np.asarray(source[key], dtype=float)
        w[:, :4] = w[:, :4] @ q.T
        net[key] = w
    for key in ("b1", "b2"):
        net[key] = np.array(source[key])
    return net


def execute(net, edges, start, *, erase=None, coordinate=False):
    z = start @ net["init"].T
    states = [z]
    for t in range(3):
        messages = np.maximum(np.hstack((z, edges)) @ net["gate"].T + net["b1"], 0)
        joined = np.maximum(np.hstack((z, messages)) @ net["merge"].T + net["b2"], 0)
        z = joined @ net["read"].T
        if t == 0 and erase is not None:
            direction = np.eye(4)[erase] if coordinate else net["init"][:, erase]
            z = z - ((z @ direction)[:, None] * direction)
        states.append(z)
    stored = np.stack(states, axis=1)
    return stored, stored @ net["decode"].T


def audit():
    codes = np.repeat(np.arange(4096), 4)
    x = (codes[:, None] >> np.arange(12)) & 1
    start = np.eye(4)[np.tile(np.arange(4), 4096)]
    plain = compile_program(np.eye(4))
    mixed = compile_program(Q)
    expected = bfs.run(bfs.program(), x, start)
    for net in (plain, mixed):
        np.testing.assert_array_equal(execute(net, x, start)[1], expected)
    counts = []
    for pos in range(4):
        direct = execute(plain, x, start, erase=pos)[1]
        aligned = execute(mixed, x, start, erase=pos)[1]
        naive = execute(mixed, x, start, erase=pos, coordinate=True)[1]
        np.testing.assert_array_equal(aligned, direct)
        # All cuts are transient. Removing one vertex at t=1 need not block later paths.
        expected_cut = expected[:, 1].copy()
        expected_cut[:, pos] = 0
        np.testing.assert_array_equal(direct[:, 1], expected_cut)
        counts.append(
            {
                "position": pos,
                "direct_changes_last": int(
                    (direct[:, -1] != expected[:, -1]).any(-1).sum()
                ),
                "coordinate_differs_after_cut": int(
                    (naive[:, 1] != direct[:, 1]).any(-1).sum()
                ),
                "coordinate_differs_last": int(
                    (naive[:, -1] != direct[:, -1]).any(-1).sum()
                ),
            }
        )
    return {
        "cases": len(codes),
        "interventions": len(codes) * 4,
        "mismatches": 0,
        "counts": counts,
    }


def render():
    root = Path(__file__).parent
    page = (root / "coding_view.html.in").read_text()
    css = (root / "coding.css").read_text()
    examples = []
    x = np.array([[int(v == u + 1) for u, v in bfs.EDGES]])
    for q, coordinate in ((np.eye(4), False), (Q, False), (Q, True)):
        net = compile_program(q)

        def trace(cut, net=net, coordinate=coordinate):
            states, decoded = execute(
                net, x, np.eye(4)[:1], erase=cut, coordinate=coordinate
            )
            return {"states": states[0].tolist(), "decoded": decoded[0].tolist()}

        examples.append([trace(cut) for cut in (None, 0, 1, 2, 3)])
    payload = {"audit": audit(), "examples": examples}
    return page.replace("__CSS__", css).replace(
        "__DATA__", json.dumps(payload, separators=(",", ":"))
    )


if __name__ == "__main__":
    print(render(), end="")
