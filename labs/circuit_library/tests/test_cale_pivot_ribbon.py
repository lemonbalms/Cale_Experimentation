import pytest

from experiments.cale import pivot_ribbon as p


def test_reserved_subjects_and_balanced_first_answer_controls():
    assert len(p.ARMS) == len(set(p.ARMS)) == 28
    assert len(p.pairs()) == 288
    for i, (x, y) in enumerate(p.pairs()):
        assert x[:-1] == y[:-1] and set(x[-1] + y[-1]) == set(p.PANELS[i // 96])
        if i >= 96:
            assert x[0] == "BD"[i % 2]
    for size in (5, 6):
        sets = [
            frozenset(word[:size])
            for cohort in (p, p.prev, p.prev.prev)
            for pair in cohort.pairs()
            for word in pair[: size - 4]
        ]
        assert len(sets) == len(set(sets))


def test_two_separate_projections_are_not_the_global_projection():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_ribbon_gpu as g

    x = torch.zeros(2, 8192)
    x[0, 0] = 3
    x[1, 2048] = 1
    d = torch.zeros(8192, dtype=torch.float64)
    d[0] = d[2048] = 1
    arms, _ = g.project(x, d)
    assert tuple(arms) == p.ARMS
    assert arms["core"][:, 0].tolist() == [0, 3]
    assert arms["core"][:, 2048].tolist() == [0, 1]
    assert arms["side"].equal(arms["core_rest"])
    assert arms["both"].equal(arms["15"])
    assert not arms["both"].equal(arms["axis"])
    assert arms["core.plus"][:, 2048:].equal(x[:, 2048:])
