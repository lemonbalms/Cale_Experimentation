import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_caper_replay as r


def test_only_bank_doses_are_matched_to_each_other():
    torch.manual_seed(581)
    bases = [r.a.axes.axes(torch.randn(4, 128)) for _ in range(3)]
    base = torch.randn(64, 128).bfloat16()
    points = torch.randn(7, 64, 4, dtype=torch.double)
    points[0] *= 2
    post, stats = r.realize(base, points, bases)
    assert post[0].equal((base.double() + points @ bases[0][2]).bfloat16())
    assert len(stats) == 2
    bank, _ = r.realize(base, r.lib.unit(points[:2]), bases)
    norms = (bank.double() - base.double()).norm(dim=-1)
    assert (norms / norms[0, 0] - 1).abs().max() < 0.04


def test_swapping_each_operand_and_final_context():
    assert r.cross(2, 3, 5, 7) == {"own": 6, "gate": 15, "up": 14, "both": 35}
    a, b, c = torch.tensor([[1, 2], [0, 3], [4, 5]], dtype=torch.bfloat16)
    assert r.rebase(a, b, c).tolist() == [5, 4]
    assert r.rebase(a, a, c).equal(c)
    assert r.rebase(a, b, b).equal(a)
