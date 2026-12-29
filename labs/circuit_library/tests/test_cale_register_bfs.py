"""The reference control has explicit truth conditions before examining the real model."""

import numpy as np

from experiments.cale import register_bfs as b


def test_all_four_vertex_directed_graphs_and_weight_interventions():
    result = b.audit()
    assert result["cases"] == 16384 and result["interventions"] == 196608
    assert len(set(result["altered_traces_by_weight"])) == 1
    assert 0 < result["altered_traces_by_weight"][0] < result["cases"]


def test_an_alternate_path_can_mask_a_real_weight_intervention():
    cycle = [(0, 1), (1, 2), (2, 3), (3, 0)]
    net = b.program()
    start = np.array([[1, 0, 0, 0]])
    for extra in [[], [(1, 3)]]:
        x = np.array([[int(v in cycle + extra) for v in b.EDGES]])
        actual = b.run(net, x, start, cut=b.EDGES.index((1, 2)))
        assert actual[0, -1].tolist() == [1, 1, 0, int(bool(extra))]
        assert b.run(net, x, start)[0, -1].tolist() == [1, 1, 1, 1]
        assert b.run(net, x, start, cut=b.EDGES.index((3, 0)))[0, -1].tolist() == [
            1,
            1,
            1,
            1,
        ]
