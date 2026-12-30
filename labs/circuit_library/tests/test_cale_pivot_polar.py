import json

import pytest

from experiments.cale import pivot_polar as p


def test_pairs_are_new_and_jobs_cover_both_panels():
    old = p.prev.pairs() + p.prev.prev.pairs() + p.prev.prev.prev.pairs()
    rows = p.pairs() + old
    assert len({frozenset(x[:-1]) for x, _ in rows}) == len(rows) == 768
    assert len({frozenset(x) for row in rows for x in row}) == 1536
    assert json.loads((p.ROOT / "pivot-polar-inputs.json").read_text()) == p.spec()
    assert [len(p.layout(i)) for i in range(3)] == [8, 8, 8]


def test_length_swap_preserves_direction_and_other_slots():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_polar_gpu as g

    h = t.ones(2, 1, 4, 2, dtype=t.bfloat16)
    u = t.tensor([[[3.0, 4.0]], [[0.0, 0.0]]])
    v = t.tensor([[[-8.0, 6.0]], [[1.0, 1.0]]])
    x, stats = g.move(h, 3, u, v)
    assert x[0, 0, 3].tolist() == [7.0, 9.0]
    assert stats[0].tolist() == [10.0, 5.0, 1.0]
    assert stats[1].tolist() == [0.0, 0.0, 0.0]
    assert t.equal(x[:, :, :3], h[:, :, :3])
    assert (h == 1).all()


def test_each_factor_has_an_independent_donor_and_its_own_baseline():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_polar_gpu as g

    refs = (
        t.arange(8).reshape(2, 1, 4, 1),
        t.arange(12),
        t.arange(24).reshape(2, 1, 12),
    )
    saved = [x.clone() for x in refs]
    for slot in (0, 3):
        for mask in range(8):
            out = g.combine(*refs, slot, mask)
            for j, z in enumerate(out):
                group = z.reshape(1 if j == 1 else 2, 4, -1)
                for i in range(4):
                    k = i if i != slot else (3 if mask & (1 << j) else 0)
                    assert group[:, i].equal(saved[j].reshape_as(group)[:, k])
                assert saved[j].equal(refs[j])
