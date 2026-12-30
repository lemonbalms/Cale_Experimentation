import pytest

from experiments.cale import pivot_bilinear as p


def test_full_confirmation_keeps_both_cues_of_both_wordings():
    pilot = {frozenset(x[:-1]) for j in range(3) for x in p.prev.pilot(j)}
    for i in range(2):
        for j, label in enumerate(p.prev.LABELS):
            seen = []
            for worker in range(3):
                words, frame = p.layout(worker)[4 * i + j]
                assert frame == label and len(words) == 64
                assert all(frozenset(s[:-1]) not in pilot for s in words)
                seen.extend(words)
            assert sorted(seen) == sorted(
                x for pair in p.prev.reserve()[96 * i : 96 * (i + 1)] for x in pair
            )


def test_interaction_removal_and_doubling_straddle_the_actual_product():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_bilinear_gpu as g

    x = t.tensor([[2.0, 2.0, 2.75, 1.75], [3.0, 1.0, 2.0, 2.0]], dtype=t.bfloat16)
    y = g.targets(x)
    assert y.tolist() == [[5.0, 4.625, 3.0], [5.0, 3.0, 4.0]]
    assert (y[:, :2].float().mean(1) == x[:, 2:].float().prod(1)).all()
