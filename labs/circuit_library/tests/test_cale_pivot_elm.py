"""Independent list history, pairing, and orientation checks."""

import json

import pytest

from experiments.cale import pivot_elm as p


def test_held_out_and_matched():
    assert p.spec() == json.loads((p.ROOT / "pivot-elm-inputs.json").read_bytes())
    seen, full, mid = p.history()
    rows = p.pairs()
    assert len(rows) == 288
    for i in range(96):
        bd, ac, prime = rows[i::96]
        assert bd[0][:5] == ac[0][:5] and not set(bd[0][:5]) & set("ABCD")
        assert prime[0][0] == "BD"[i % 2] and [w[1:] for w in ac] == [
            w[1:] for w in prime
        ]
        assert frozenset(bd[0][1:5]) not in mid
        mid.add(frozenset(bd[0][1:5]))
        for pair, panel in zip((bd, ac, prime), p.PANELS, strict=True):
            assert pair[0][:5] == pair[1][:5] and {x[5] for x in pair} == set(panel)
            assert panel.index(pair[0][5]) == "BD".index(bd[0][5])
            for w in pair:
                assert len(set(w)) == 6 and frozenset(w) not in full
                full.add(frozenset(w))
                assert all(frozenset(q) not in seen for q in (w[:5], w[1:]))


def test_equal_lengths_independent_of_natural_motion():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_elm_gpu as worker

    ids = torch.tensor([32, 34, 34, 32] * 16)
    x = torch.zeros(64, 8192, dtype=torch.bfloat16)
    x[:, 0] = torch.arange(64)
    u = torch.eye(1, 8192, dtype=torch.float64)[0]
    arms, record = worker.equal(x, u, ids)
    assert tuple(arms) == p.ARMS and arms["core"].equal(arms[p.FULL])
    for length in p.LENGTHS:
        assert (arms[str(length)][:, 0] - x[:, 0]).equal((ids - 33) * length)
        assert record["projected"][str(length)] == [length] * 64
        for s in p.SUFFIXES[1:]:
            v = arms[str(length) + s].double() - x.double()
            assert (v @ u == 0).all() and (v.norm(dim=1) == length).all()
