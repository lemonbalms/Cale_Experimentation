import pytest

from experiments.cale import pivot_lyra as p


def test_disjoint_crossover_matches_both_length_sources():
    pairs = p.pairs()
    old = {frozenset(w[1:5]) for row in p.ref.pairs() for w in row}
    assert len({frozenset(row[0][1:5]) for row in pairs} | old) == 192
    for i in range(24):
        j = p.partner(i)
        assert (
            p.partner(j) == i
            and p.FRAMES[i % 8][:2] == p.FRAMES[j % 8][:2]
            and j % 2 != i % 2
        )
        for n in range(96):
            a, b = (pairs[k // 8 * 96 + n] for k in (i, j))
            if i >= 16:
                b = b[::-1]
            assert [w[0 if i % 2 == 0 else -1] for w in a] == [
                w[0 if j % 2 == 0 else -1] for w in b
            ]
            assert all(w[1:5] == a[0][1:5] for w in a + b)
    assert len(p.READERS) == len(set(p.READERS)) == 26 and len(p.ARMS) == 13


def test_magnitude_does_not_import_the_other_sign_or_offset():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_lyra_gpu as g

    x = torch.zeros((2, 8192))
    x[0, 0] = 2
    other = x.clone()
    other[:, 0] = torch.tensor([-5, 6])
    u = torch.zeros(8192, dtype=torch.float64)
    u[0] = 1
    a, d = g.edits(x, other, u)
    assert tuple(a) == p.ARMS and d["step"] == [-2, 2] and d["match"] == [-11, 11]
    assert a["core"][:, 0].tolist() == [0, 2] and a["match"][:, 0].tolist() == [-9, 11]
    y = other.clone()
    y[:, 0] = 0
    a, _ = g.edits(x, y, u)
    assert a["match"].equal(x)


def test_all_reader_updates_have_fixed_magnitude_and_opposite_rows():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_lyra_gpu as g

    x = torch.zeros((2, 2048), dtype=torch.bfloat16)
    x[:, 0] = torch.tensor([0.25, -0.25])
    v = torch.eye(6, 2048, dtype=torch.float64)
    axes = {
        "vectors": {k: [v[i].tolist(), v[5].tolist()] for i, k in enumerate(p.AXES)},
        "radius": 0.25,
    }
    w, stats = g.variants(x, axes, v[4:5])
    assert tuple(w) == p.READERS[:-1]
    for key in p.TREATMENTS:
        a = w[key] - x
        assert a[0].equal(-a[1])
        assert float(a[0].norm()) == stats[key]["radius"] and stats[key]["leak"] == [
            0,
            0,
            0,
        ]
        assert (w[key + "_plus"] - x).equal(x - w[key + "_minus"])
