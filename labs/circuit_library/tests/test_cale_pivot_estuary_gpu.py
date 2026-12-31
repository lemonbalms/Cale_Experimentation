"""Exercise all six recombinations and both polarities without the checkpoint."""

import pytest

torch = pytest.importorskip("torch")

from experiments.cale import pivot_estuary_gpu as gpu

b = gpu.bridge


def test_factorial_requires_deletion_and_exact_reloading(monkeypatch):
    monkeypatch.setattr(b, "project", lambda w, *x: torch.stack(x) @ w.T)
    x = torch.tensor([[5.0, 3.0, 4.0], [4.0, 8.0, 7.0]])
    y = torch.tensor([[1.0, -1.0, 9.0], [6.0, 2.0, 2.0]])
    w = torch.eye(3)
    cols = torch.tensor([0, 1])
    mask = w.index_fill(1, cols, 0)
    r = b.factorial(w, (cols, mask, w), x, y)
    assert r["native"].equal(x)
    assert r["all"].equal(y)
    assert r["mid"].tolist() == [[3, 1, 4], [5, 5, 7]]
    assert r["flip"].tolist() == [[1, -1, 4], [6, 2, 7]]
    assert r["omit"].tolist() == [[5, 3, 9], [4, 8, 2]]
    assert r["plus"].tolist() == [[2, 2, 4], [-1, 3, 7]]
    assert r["minus"].tolist() == [[-2, -2, 4], [1, -3, 7]]
    assert r["cut"].tolist() == [[0, 0, 4], [0, 0, 7]]
    with pytest.raises(ValueError, match="weight restoration"):
        b.factorial(w, (cols, mask, mask), x, y)
    with pytest.raises(ValueError, match="masked projection"):
        b.factorial(w, (cols, w, w), x, y)


def test_controls_have_both_signs_and_use_the_receivers_radius():
    x = torch.zeros(4, 8192, dtype=torch.bfloat16)
    y = x.clone()
    y[:, 0] = 2
    peer = y.double().roll(1, 1) * 9
    pts, g = b.transport(x, y, y.double(), peer)
    assert pts[0].equal(y) and pts[::2].equal(-pts[1::2])
    assert pts[2].equal(y.roll(1, 1))
    assert (pts[4, :, 1024] == -2).all()
    assert (pts[6, :, 4096] == -2).all()
    rows = [{"geometry": dict.fromkeys(gpu.p.SOURCES, g)}] * 3
    assert all(m["matched"] for m in gpu.verify.geometry(rows, 0).values())
    with pytest.raises(ValueError, match="empty transfer"):
        b.transport(x, y, x.double(), peer)


def test_donor_permutation_does_not_swap_questions_or_blocks():
    for i in range(24):
        for k in gpu.p.SOURCES:
            j, h, rev = b.source_indices(i, k)
            assert j ^ 1 == h and i % 2 == j % 2
            assert rev == (k in ("reversed", "novelRev"))
            assert j == (i if k == "home" else gpu.p.donor(i, k.startswith("novel")))
    x = torch.tensor([[4.0, 8.0, 10.0]])
    y = torch.tensor([[0.0, 2.0, 0.0]])
    q = torch.tensor([0, 1])
    out = b.signed_projection(torch.eye(3), q, x, y, torch.tensor([[1.0, 2.0]]))
    assert out.tolist() == [[2, 3, 0, 4, 6, 0]]
    assert b.signed_projection(torch.eye(3), q, y, x, torch.tensor([[1.0, 2.0]])).equal(
        -out
    )
