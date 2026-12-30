"""Synthetic controls for signed replication and layer attribution."""

import numpy as np

from experiments.cale import pivot_sorrel_report as r

d = r.data


def test_zero_stream_is_allowed_but_zero_total_and_stream_mismatch_veto():
    g = np.broadcast_to(np.eye(3), (3, 2, 4, 3, 3)).copy()
    g[:, :, 1] = 0
    assert d.dose(g)["matched"]
    g[2, 1, 0, 2, 2] = 1.12
    assert not d.dose(g)["matched"]
    g[2, 1] = 0
    assert not d.dose(g)["matched"]
    g[2, 1, 0] = np.eye(3)
    g[2, 1, 0, 0, 1] = g[2, 1, 0, 1, 0] = 0.06
    assert not d.dose(g)["matched"]


def test_sustained_prefix_must_survive_every_later_write():
    z = [1, 0, 1, -1, 1, 1]
    assert r.onset(z) == ["0a", "2a"]
    assert r.onset(z, -1) == ["1m", None]
    assert r.onset([0, 0]) == [None, None]


def test_sign_requires_reversal_and_two_panels():
    frames = {}
    n = len(d.edges(0) + d.PARAM)
    k = d.edges(0).index("fixed3")
    for i in (1, 7, 9, 15):
        sign = int(i % 8 == 7)
        v = [{"pass": np.zeros((n, 4), bool)} for _ in range(2)]
        v[sign]["pass"][k, 3] = True
        frames[f"{i}.C"] = {"votes": v}

    def assess():
        return r.replicated(frames, "C", 1, 0, 3, "fixed3")

    assert assess() == [0, 0, 0, 1]
    frames["15.C"]["votes"].reverse()
    assert assess() == [0, 0, 0, 0]


def test_delta_of_reader_effects_preserves_paired_origin():
    host = np.zeros((96, 7))
    table = {k: host for k in d.keys(1)}
    for state, c in zip(("host", "P", "PT"), (2, 3, 8), strict=True):
        table[f"unique3.actual.{state}"] = host + c
    result = r.changes(table, 1)
    assert result.shape == (96, 31, 3, 4)
    assert (result[:, -2, 0] == 1).all() and (result[:, -1, 0] == 6).all()
    assert not result[:, :, 1:].any()


def test_complete_inventory_has_three_variants_and_four_origins():
    for i in range(4):
        keys = d.keys(i)
        assert sum(k.startswith("grid") for k in keys) == 16
        assert len(d.edges(i) + d.PARAM) == (193 if i in (0, 3) else 31)
        assert all(k + "." + v in keys for k in d.edges(i) for v in r.p.VARIANTS)
