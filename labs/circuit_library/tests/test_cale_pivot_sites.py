import numpy as np
import pytest

from experiments.cale import pivot_sites as p


def test_suffix_and_disjoint_items():
    past = {frozenset(w) for g in p.PAST for w in g}
    new = {frozenset(w) for g in p.panels() for w in g}
    assert len(past) == 2136 and len(new) == 192 and past.isdisjoint(new)
    assert [i for i, x in enumerate(p.SUFFIX) if x == 198] == list(p.LINES)
    assert p.SPELL[1] == p.SPELL[4] == "\n"
    assert p.TOP + 384 == 406 and len(p.metadata(1)["words"]) == 128
    x = {
        k: {m: np.zeros((96, 2)) for m in ("native", "other", "gap", "target_gap")}
        for k in p.ARMS
    }
    x["live"]["other"][:, 1] = 1
    x["clean"]["native"][:23, 1] = 1
    x["post27"]["other"][20:40, 1] = 1
    z = p.terms({"A": x, "B": x})
    assert len(z) == 128 and z["A.specific.1.wins"][0].sum() == 56


def test_rectangular_subsets_and_removal():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_sites_gpu as g

    d = torch.ones(2, 7, 128, dtype=torch.double)
    out = g.edits(d, d[0], d[0])
    for j, size in [(1, 256), (3, 7), (5, 2)]:
        assert out[j].sum() == 2 * size and torch.equal(out[j] + out[j + 1], d)
    assert out[5][0, 1, 22] and out[5][0, 4, 22]
    assert torch.equal(out[7] + out[8], out[9])
    with pytest.raises(ValueError, match="energy"):
        g.select(d[0], torch.ones(2048, 128))


def test_two_sites_are_disjoint_from_moved_output_and_complement():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_sites_gpu as g

    w = torch.eye(4)
    data = torch.ones(64, 26, 4)
    y = g.engine.pack(data)
    y[9][:, [20, 23], 0] = 4
    weights = {"reload": w, "zero": w.clone(), "near": w.clone(), "next": w.clone()}
    weights["zero"][:, 0] = 0
    out, stats = g.compare(data, data.clone(), weights, 8)
    z = g.engine.pack(out)
    assert stats.shape == (2, 3, 3) and (stats[:, :, 1] == 1).all()
    assert z[28, :, :, 0].sum() == 4 and z[29, :, :, 0].sum() == 48
    assert (z[28, :, :, 0] + z[29, :, :, 0] == 1).all()
    assert (z[21][:, [19, 22], 0] == 4).all() and z[27].equal(y[8])
