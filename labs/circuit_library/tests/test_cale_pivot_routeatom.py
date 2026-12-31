import json

import pytest

from experiments.cale import pivot_routeatom as p


def test_unseen_lists_prior_anchor_and_full_cross():
    assert p.spec() == json.loads((p.ROOT / "pivot-routeatom-inputs.json").read_bytes())
    assert (
        len(set(json.loads((p.ROOT / "pivot-routeatom-tokens.json").read_bytes()))) == 3
    )
    fresh = {frozenset(q) for s in p.stems() for q in p.panels(s)}
    assert len(fresh) == 3840 and fresh.isdisjoint(p.used()[2])
    assert p.N == 43 and len(p.stems()) == 768
    for j in range(3):
        assert p.words(j, 0) == p.prev.words(j, 0)
        for i in range(4):
            for n in (1, 4, 7):
                assert (
                    p.words(j, n + i * 9) == p.stems()[192 * i + j : 192 * (i + 1) : 3]
                )
    assert len(set(p.ARMS)) == len(p.ARMS) == 142
    assert p.CALLS[-2:] == (2580, 6192)
    assert len(p.SLOTS) == 32 and "15" not in p.TERMS


def test_one_substitution_never_duplicates_an_expert():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_routeatom_gpu as a

    x = t.arange(8).repeat(3, 1)
    y = t.tensor(
        [[1, 0, 2, 3, 4, 5, 6, 7], [10, 2, 3, 8, 4, 5, 6, 7], [1, 0, 2, 3, 4, 5, 6, 9]]
    )
    member, order = a.crossed(x, y)
    assert member.tolist() == [
        list(range(8)),
        [10, 8, 2, 3, 4, 5, 6, 7],
        [0, 1, 2, 3, 4, 5, 6, 9],
    ]
    assert order.tolist() == [y[0].tolist(), [0, 2, 3, 1, 4, 5, 6, 7], y[0].tolist()]
    other, changed = a.crossed(x, y, True)
    assert other[1, :2].tolist() == [8, 10] and changed[1, :4].tolist() == [1, 2, 3, 0]
    for rank in range(8):
        one, omit = a.toggle(x, member, rank)
        for row in [*one, *omit]:
            assert len(set(row.tolist())) == 8
        assert t.all((one != x).sum(1) <= 1) and t.all((omit != member).sum(1) <= 1)
        assert one[:, rank].equal(member[:, rank]) and omit[:, rank].equal(x[:, rank])
    y[0, 0] = 0
    with pytest.raises(ValueError):
        a.crossed(x, y)


def test_each_edit_uses_mixed_weights_and_correct_formula_sign(monkeypatch):
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_routeatom_gpu as a

    g = a.g
    formula = p.RULES["heads"]

    def fake(ex, x, ids, w):
        return (ids * w).sum(1, keepdim=True) + x

    monkeypatch.setattr(g.tally, "fixed", fake)

    def entry(ids):
        fixed = t.tensor([ids])
        x = t.ones(1, 1, dtype=t.float64)
        w = t.arange(8, 0, -1, dtype=t.float64)[None, :]
        return {"x": x, "w": w, "ids": fixed, "shared": x, "gain": x, "res": x}

    bank = {k: entry(list(range(8))) for k in formula}
    mixed = entry([0, 1, 2, 3, 4, 5, 6, 7])
    bank["1"]["ids"][0, 7] = 17
    bank["9"]["ids"][0, 6] = 11
    bank["h2"]["ids"][0, :2] = t.tensor([1, 0])
    for row in bank.values():
        row["w"].zero_()
    ref = fake(None, mixed["x"], mixed["ids"], mixed["w"]) + 2
    # Original ranks contribute +1, +10, -20.
    z = a.extend(None, bank, mixed, {"weights": ref - 9, "fixed": ref})
    assert z["member"].equal(ref + 1) and z["order"].equal(ref - 10)
    assert z["one.1.7"].equal(ref + 11) and z["omit.1.7"].equal(ref - 19)
    assert z["one.9.6"].equal(ref - 19) and z["omit.9.6"].equal(ref + 11)
    assert z["one.h2.0"].equal(ref - 9)
    assert z["restored"].equal(ref - 9)
