import json

import pytest

from experiments.cale import pivot_deposit as p


def test_protocol_has_all_corners_and_disjoint_lists():
    assert json.loads((p.ROOT / "pivot-deposit-inputs.json").read_text()) == p.spec()
    all_rows = p.pairs() + p.prev.pairs() + p.prev.prev.pairs()
    assert len({frozenset(a[:-1]) for a, b in all_rows}) == 864
    assert len(dict.fromkeys(p.ARMS)) == len(p.ARMS) == 48


def test_only_and_omit_one_token_are_complementary():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_deposit_gpu as g

    x = t.arange(4 * 64 * 3).reshape(4, 64, 3)
    for i in p.POSITIONS:
        a, b = g.select(x, i, True), g.select(x, i, False)
        assert (a + b).equal(x + g.arrow.peer(x))
        assert a[0, i].equal(x[1, i]) and b[0, i].equal(x[0, i])
        assert (x != a).sum() == 12
    assert g.swap_final(x).equal(g.select(x, 63, True))
    assert g.swap_final(g.swap_final(x)).equal(x)
