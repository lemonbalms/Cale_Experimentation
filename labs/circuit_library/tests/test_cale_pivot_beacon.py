import pytest

from experiments.cale import pivot_beacon as p


def test_same_outputs_reused_for_both_inputs():
    assert len(set(p.ARMS)) == len(p.ARMS) == 18
    assert p.arm("original", p.NATIVE) == p.NATIVE


def test_erasure_preserves_midpoint_and_reflection_changes_only_one_component():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_beacon_gpu as g

    rows = torch.tensor(
        [[2.0, 3.0, 4.0, 5.0], [0.0, -1.0, 4.0, 2.0]], dtype=torch.float64
    )
    u = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    edits, stats = g.variants(rows, u)
    for v in edits.values():
        assert v.sum(0).equal(rows.sum(0))
    assert edits["erase"][:, 0].tolist() == [1.0, 1.0]
    assert edits["invert"][:, 0].tolist() == [0.0, 2.0]
    assert edits["invert"][:, 1:].equal(rows[:, 1:])
    assert stats["gram"]["erase"][0] == [2.0, 0.0, 0.0]
    assert stats["gram"]["invert"][0] == [8.0, 0.0, 0.0]
    d = torch.zeros(4, 2048)
    d[0, 0] = 2
    d[2, 1] = 1
    d[1, 2] = 300
    assert torch.allclose(
        g.predicted(d.flatten())[:3], torch.tensor([0.5**0.5, 0.5**0.5, 0.0])
    )
