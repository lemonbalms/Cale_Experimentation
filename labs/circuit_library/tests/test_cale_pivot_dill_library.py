import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_dill_library as lib


def test_equal_contribution_per_donor_and_one_common_length():
    v = torch.zeros((2, 2, 2, 2, 96, 4), dtype=torch.float64)
    v[:, :, :, 0, :, 0] = 1
    v[:, :, :, 1, :, 1] = 3
    v[:, :, :, 0, :48, 0] = 0
    v[:, :, :, 0, :48, 2] = 9
    code = lib.summarize(v)
    assert code.shape == (2, 4)
    assert torch.allclose(code.norm(dim=1), torch.full((2,), 3.0, dtype=v.dtype))
    assert code[0, 0] == code[0, 2] and code[1].tolist() == [0, 3, 0, 0]
    v[0, 0, 0, 0, 0] = 0
    with pytest.raises(ValueError, match="nonzero"):
        lib.summarize(v)


def test_crossed_donor_labels():
    for j, code in enumerate(("BD", "DB")):
        for i in (0, 1):
            assert "DB"[lib.index(j, i)] == code[i]
