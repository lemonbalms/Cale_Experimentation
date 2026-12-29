"""Compare the compiled programs with set propagation outside the network."""

from pathlib import Path

import numpy as np
import pytest

from experiments.cale import register_coding as c


def test_interventions_match_independent_boolean_reachability():
    codes = np.repeat(np.arange(4096), 4)
    x = (codes[:, None] >> np.arange(12)) & 1
    start = np.eye(4)[np.tile(np.arange(4), 4096)]
    edges = np.zeros((len(x), 4, 4), dtype=bool)
    for k, (u, v) in enumerate(c.bfs.EDGES):
        edges[:, u, v] = x[:, k]
    for pos in (None, 0, 1, 2, 3):
        states = [start.astype(bool)]
        for t in range(3):
            v = states[-1]
            updated = v | (edges & v[:, :, None]).any(1)
            if t == 0 and pos is not None:
                updated[:, pos] = False
            states.append(updated)
        for q in (c.Q, np.eye(4)):
            _, decoded = c.execute(c.compile_program(q), x, start, erase=pos)
            np.testing.assert_array_equal(decoded, np.stack(states, axis=1))


def test_incorrect_basis_and_individual_coordinate_cut():
    with pytest.raises(AssertionError):
        c.compile_program(c.Q * 2)
    report = c.audit()
    assert report["interventions"] == 65536 and report["mismatches"] == 0
    assert sum(d["coordinate_differs_last"] for d in report["counts"]) == 28432
    assert Path("experiments/cale/coding.html").read_text() == c.render()
