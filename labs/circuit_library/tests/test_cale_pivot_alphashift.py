import json

import pytest

from experiments.cale import pivot_alphashift as p


def test_assignment_and_independence():
    assert p.spec() == json.loads(
        (p.ROOT / "pivot-alphashift-inputs.json").read_bytes()
    )
    assert (
        len(set(json.loads((p.ROOT / "pivot-alphashift-tokens.json").read_bytes())))
        == 3
    )
    new = {frozenset(w) for s in p.stems() for w in p.panels(s)}
    assert len(new) == 960 and new.isdisjoint(p.archive()[2])
    assert p.CALLS == (30,) * 34 + (120, 140, 160, 180, 200, 220)
    for j in range(3):
        for i in range(5):
            assert p.words(j, i) == p.words(j, i + 5)
            for w, ids in zip(p.words(j, i), p.labels(j, i), strict=True):
                assert len(set(w)) == len(w) == 6
                assert ("A" in w) == (i >= 3) and ("U" in w) == (i in (1, 2))
                assert (ids[0] == 32) == (i == 3)
                assert (ids[-1] == 32) == (i == 4)
                assert not set(w).intersection("BCD")


def test_pair_swap_and_controls():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_alphashift_gpu as g

    a, b = t.randn(2, 4, 5, 32).bfloat16()
    tail, head = g.split(a, b)
    assert t.equal(t.cat([tail[:, :-1], head[:, -1:]], 1), a)
    assert t.equal(t.cat([head[:, :-1], tail[:, -1:]], 1), b)
    f = p.ROOT / "pivot-745" / p.bundle.NAME
    if not f.exists():
        pytest.skip("regenerate 745")
    tool = p.bundle.Intervention(f)
    d = t.from_numpy(p.bundle.decode(f.read_bytes()).copy())
    x = t.randn(3, 64, 8192).bfloat16()
    y = g.edits(x, tool, d)
    assert set(y) == set(p.FIXED[1:])
    for k in ("minus60", "orth60", "only60"):
        assert t.equal(y[k][:, 0], x[:, 59])
    assert t.equal(y["minus60"][:, 1], y["negative"][:, 1])
    assert t.equal(y["orth60"][:, 1], y["rotation"][:, 1])
    assert t.equal(y["only60"][:, 1], y["mean"][:, 1])
