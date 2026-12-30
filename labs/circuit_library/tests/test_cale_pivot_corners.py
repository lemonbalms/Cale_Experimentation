import pytest

from experiments.cale import pivot_corners as p


def test_old_pilot_and_replication_share_no_unordered_stems_or_lists():
    old = p.prev.pairs()
    pilot = [pair for panel in p.sets() for pair in panel[: p.N]]
    allrows = old + pilot + p.reserve()
    assert len({frozenset(row[0][:-1]) for row in allrows}) == len(allrows) == 480
    assert len({frozenset(x) for row in allrows for x in row}) == 960
    for k, rows in zip(p.PANELS, p.sets(), strict=True):
        for a, b in rows:
            assert a[:-1] == b[:-1] and len(set(a)) == len(set(b)) == 6
            assert {a[-1], b[-1]} == set(k)
    assert sorted(x for j in range(3) for x in p.pilot(j)) == sorted(
        x for pair in pilot for x in pair
    )
    assert all(len(p.pilot(j)) == 64 for j in range(3))


def test_column_projection_distinguishes_sign_and_loss_of_alignment():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_corners_gpu as g

    x = t.tensor([[2.0, -3.0, 1.0]])
    u = t.tensor([[0.0, 1.0, 0.0]])
    assert g.axis(x, u).tolist() == [[-3, 1, 14]]
    assert g.axis(-x, u).tolist() == [[3, 1, 14]]
    assert g.axis(t.zeros_like(x), u).tolist() == [[0, 1, 0]]
