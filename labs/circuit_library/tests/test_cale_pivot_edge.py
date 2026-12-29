import numpy as np
import pytest

from experiments.cale import pivot_edge as p


def test_independent_lists_and_edges():
    groups = [p.r.prior.p.sample(), *p.r.panels(), *p.last.panels(), *p.panels()]
    assert len({frozenset(w) for g in groups for w in g}) == 792
    assert len(p.inputs()["meta"]) == 2 and len(p.I) == 32
    x = {k: {"target_gap": np.ones((96, 2)), "other": np.ones((96, 2))} for k in p.TAGS}
    x["block.ltail"]["other"][:, 0] = 0
    assert p.terms(x)["receiver.post27-block.ltail.0.wins"][0].min() == 1


def test_sender_receiver_and_query_integrity():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_edge_gpu as m

    x = torch.arange(64 * 29 * 4).reshape(64, 29, 4)
    a = m.pack(x)
    for i in (20, 23, 26):
        y = m.hybrid(x, 11, i)
        z = m.pack(y)
        changed = x.clone()
        changed[16:] += 100
        v = m.pack(m.receive(x, changed, 11, i))
        assert z[:, :, 11:].equal(a[:, :, 11:])
        for t, (start, end, left, right, layers) in p.ROUTES.items():
            for direction, donor in (("add", 1), ("block", 0)):
                j = p.I[direction + "." + t]
                for k in range(29):
                    active = i in layers
                    source = donor if active and start <= k - 11 < end else j
                    assert z[j, :, k].equal(a[source, :, k])
                    assert v[j, :, k].equal(
                        a[j, :, k] + 100 * int(active and left <= k - 11 < right)
                    )


def test_full_read_recreates_both_counterfactuals():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_edge_gpu as m

    h = torch.arange(2 * 29 * 4, dtype=torch.float32).reshape(2, 29, 4).repeat(32, 1, 1)
    for i in range(15, 40):
        if i >= 16:
            raw = h.cumsum(1)
            if i in p.r.LAYERS:
                fresh = m.hybrid(h, 11, i).cumsum(1)
                raw = m.receive(raw, fresh, 11, i)
            h = h + raw / 32
        h = m.boundary(h, 11, i)
    v = m.pack(h)
    assert v[p.I["add.all"]].equal(v[7]) and v[p.I["block.all"]].equal(v[5])
    assert not v[7].equal(v[5])
    v[7, 0, 12, 1] += 100
    with pytest.raises(ValueError):
        m.boundary(h, 11, 39)
