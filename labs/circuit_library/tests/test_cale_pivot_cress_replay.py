import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_cress_replay as r


def test_each_transplant_has_only_its_declared_dependencies():
    g, u, v, w, other, fixed = [
        torch.tensor([a], dtype=torch.bfloat16) for a in (4, -1, 1, -4, 3, -1.5)
    ]
    a = r.operands(g, u, v, w, other, fixed)
    b = r.operands(g, u, v, w + 1, other, fixed)
    assert {k: int(x) for k, x in a.items()} == {
        "up": -16,
        "gate": -1,
        "both": -4,
        "other": 12,
        "fixed": -6,
    }
    assert {k for k in a if a[k] != b[k]} == {"up", "both"}
    assert a["both"].equal(g * u)


def test_previous_donor_sampling_is_fixed_within_question():
    from experiments.cale import pivot_cress as p

    bank = torch.arange(384 * 4).view(4, 384)
    assert bank[3, p.donors(7, 0)].shape == (64,)
    assert (bank[3, p.donors(7, 0)] >= 3 * 384).all()
    assert p.donors(7, 0) != p.donors(7, 1)
