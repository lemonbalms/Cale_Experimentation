"""Independent sampling, four-stream selectors, and isolated A/C decoder edits."""

import json

import pytest

from experiments.cale import pivot_aspen as p


def test_aspen_pairs_cross_endings_without_changing_the_prefix():
    assert p.spec() == json.loads((p.ROOT / "pivot-aspen-inputs.json").read_bytes())
    rows = p.pairs()
    seen, full, mid = p.history()
    assert len({frozenset(a[1:5]) for a, b in rows}) == 96
    for i in range(96):
        a, b = rows[i]
        c, d = rows[i + 96]
        assert a[:-1] == b[:-1] == c[:-1] == d[:-1]
        assert ord(a[-1]) ^ ord(c[-1]) in (3, 7)
        assert ord(a[-1]) - 33 ^ (ord(c[-1]) - 33) == 1
        assert (ord(a[-1]) - 33) ^ (ord(d[-1]) - 33) == 3
        assert (ord(b[-1]) - 33) ^ (ord(d[-1]) - 33) == 1
        assert {t[-1] for t in (a, b, c, d)} == set("ABCD")
    for a, b in rows:
        for w in (a, b):
            assert frozenset(w[1:5]) not in mid and frozenset(w) not in full
            assert frozenset(w[:-1]) not in seen and frozenset(w[1:]) not in seen


def test_stream_order_and_exact_projection():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_aspen_gpu as m

    a = t.zeros((2, 8192))
    b = t.ones_like(a)
    for j in range(16):
        v = m.streams(a, b, j)
        assert (v[:, ::2048] == t.tensor([(j >> k) & 1 for k in range(4)])).all()
        assert v.sum() == 4096 * j.bit_count()
    v, step = m.exchange(a, b, t.eye(1, 8192, dtype=t.double).flatten())
    assert step == [1, 1] and v.sum() == 2 and v[:, 0].sum() == 2


def test_decoder_restore_on_failure_and_directional_control():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_aspen_gpu as m

    h = t.nn.Linear(8, 16, bias=False)
    ids = t.tensor([2, 4])
    orig = h.weight.detach().clone()
    d = t.tensor([3, 0, 0, 0, 0, 0, 0, 0])
    edits, g = m.proposals(orig[ids], d)
    assert edits["joint"][:, 0].count_nonzero() == 0
    assert edits["C"][0].equal(orig[2]) and edits["A"][1].equal(orig[4])
    assert t.tensor(g["grams"])[:, 0, 2:].count_nonzero() == 0
    with pytest.raises(RuntimeError), m.install(h, ids, edits["joint"]):
        assert h.weight[ids].equal(edits["joint"])
        raise RuntimeError()
    assert h.weight.equal(orig)
