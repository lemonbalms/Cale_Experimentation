import json

import pytest

from experiments.cale import pivot_readbasis as p


def test_disjoint_stems_only_anchor_is_reused():
    assert p.spec() == json.loads((p.ROOT / "pivot-readbasis-inputs.json").read_bytes())
    assert (
        len(set(json.loads((p.ROOT / "pivot-readbasis-tokens.json").read_bytes()))) == 3
    )
    new = {frozenset(q) for s in p.stems() for q in p.panels(s)}
    assert new.isdisjoint(p.used()[2]) and len(new) == 960
    for j in range(3):
        assert p.words(j, 0) == p.prior.words(0, 0)
        for i in range(1, 6):
            assert p.words(j, i) == p.words(j, i + 5) == p.words(j, i + 10)


def test_plan_has_all_controls():
    assert len(p.ARMS) == len(set(p.ARMS)) == 110
    assert len(p.ROWS) == 16
    assert p.CALLS[38:] == (1824, 1792)


def test_projection_archive_and_edits(tmp_path):
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_readbasis_gpu as g

    gen = t.Generator().manual_seed(p.SEED)
    u, v = (t.randn(64, 32, 128, generator=gen).bfloat16() for _ in range(2))
    delta = v.double() - u.double()
    file = tmp_path / "basis.fp32"
    m, meta = g.archive(delta, file)
    assert meta["bytes"] == 16384 and m.equal(delta.mean(0).float())
    with pytest.raises(FileExistsError):
        g.archive(delta, file)
    info = []
    all_arms = dict(g.interventions(u, v, m, info))
    assert all_arms["undo.1"].equal(u)
    for k in p.PAIRS:
        i, j = p.prior.PAIRS[k]
        assert all_arms[f"only.{k}.1"][:, i:j].equal(v[:, i:j])
        assert all_arms[f"rest.{k}.1"][:, i:j].equal(u[:, i:j])
        assert not all_arms[f"drop.{k}.1"][:, i:j].any()
    assert set(all_arms) == {k for k in p.ARMS if k.endswith(".1")}
    assert t.allclose(t.tensor(info)[0, :, 4].mean(), t.tensor(1.0))
    assert t.allclose(
        all_arms["mean.p2.1"][:, 2:4], (u[:, 2:4].double() + m[2:4].double()).bfloat16()
    )
    par, perp, rot, data = g.components(delta[:, 2:4], m[2:4])
    assert t.allclose(data[:, 0], data[:, 1] + data[:, 2])
    assert t.allclose(delta[:, 2:4], par + perp)
    assert (rot * m[2:4]).sum().abs() < 1e-8
