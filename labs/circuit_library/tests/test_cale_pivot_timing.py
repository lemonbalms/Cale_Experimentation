"""The three temporal bits, matching, and the second causal implementation."""

import numpy as np
import pytest

from experiments.cale import pivot_timing as p


def test_fixed_lists_cross_wording_not_cohorts():
    all_sets = p.f.existing() + p.f.panels() + p.panels()
    assert len({frozenset(w) for g in all_sets for w in g}) == 1368
    assert [m["start"] for m in p.inputs()["meta"]] == [[45, 45], [46, 46]] * 2
    assert len(p.I) == len(p.ARMS) == 32
    for j in range(3):
        rows = p.metadata(j)["words"]
        assert rows[:32] == rows[32:64] and rows[64:96] == rows[96:]
        assert len(set(rows)) == 64


def test_complement_and_temporal_order():
    for i in range(16, 28):
        for b in p.BITS:
            k, s = p.schedule("send." + b, i)
            j, t = p.schedule("block." + b, i)
            assert (k, j) == ("prefix", "clean")
            assert sorted(s + t) == list(range(18))
            assert s == tuple(
                pos
                for pos in range(18)
                if b[0 if i < 20 else 1 if pos < 11 else 2] == "1"
            )
        if i >= 20:
            for e in ("0", "1"):
                assert p.schedule("seps." + e, i)[1] == (1, 2, 4, 5, 7, 8, 10)
                assert p.schedule("except." + e, i)[1] == (
                    0,
                    3,
                    6,
                    9,
                    11,
                    12,
                    13,
                    14,
                    15,
                    16,
                    17,
                )
                assert p.schedule("minus." + e, i) == ("rot-", tuple(range(11, 18)))


def test_paired_difference_uses_strongest_control_and_has_no_double_counts():
    def empty():
        return {
            k: {v: np.zeros((96, 2), dtype=int) for v in p.METRICS.values()}
            for k in p.ARMS
        }

    a, b = empty(), empty()
    a["send.001"]["other"][:3, 1] = 1
    a["seps.0"]["other"][0, 1] = 1
    a["minus.0"]["other"][1, 1] = 1
    b["send.110"]["other"][:, 0] = 1
    b["send.111"]["other"][:, 1] = 1
    z = p.terms(a, b)
    assert len(z) == 128 and all(v[0].shape == (96,) for v in z.values())
    assert z["A.tail0.control.1.wins"][0].sum() == 1
    assert np.all(z["direction.B.wins"][0] == 2)
    assert np.all(z["wording.data.wins"][0] == 1)
    assert np.all(z["wording.tail.wins"][0] == 1)
    assert sum(v[1] > 0 for v in z.values()) == 16


def test_independent_complementary_implementations_and_early_closure():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_timing_gpu as g

    e = 11
    h = torch.arange(2 * 29 * 4, dtype=torch.float64).view(2, 29, 4).repeat(32, 1, 1)
    for i in range(15, 40):
        z = h.cumsum(1)
        if 16 <= i <= 27:
            donors, mask = g.layout(i < 20, h.device)
            alt = g.hybrid(h, e, donors)
            assert alt[:, e:].equal(h[:, e:])
            z = g.splice(z, alt.cumsum(1), e, mask)
        h = g.boundary(h + z / 31, e, i)
        if i == 21:
            bad = h.clone()
            bad[2 * p.I["block.011"], 14, 0] += 10
            with pytest.raises(ValueError, match="two routes"):
                g.boundary(bad, e, i)
    x = g.engine.pack(h)
    assert not x[p.I["send.010"]].equal(x[p.I["send.100"]])
    for a, b in p.REPLAYS:
        assert x[p.I[a]].equal(x[p.I[b]])
