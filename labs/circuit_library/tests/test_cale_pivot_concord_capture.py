"""The CPU decoder must use exactly the saved basis after a projector comparison."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_concord_capture as cap


def test_rotated_basis_is_read_from_the_exact_saved_pack_but_bad_space_fails():
    q = torch.eye(32, dtype=torch.float64)[:, :12]
    saved = {"part": q.roll(3, 1)}
    a = cap.bound_parts({"part": q}, saved)
    assert a["part"] is saved["part"]
    with pytest.raises(ValueError, match="different principal"):
        cap.bound_parts({"part": q}, {"part": q.roll(1, 0)})


def test_natural_read_matches_direct_vocabulary_contrasts():
    gen = torch.Generator().manual_seed(679)
    op = torch.randn(2048, 4096, generator=gen, dtype=torch.bfloat16)
    rows = torch.randn(58, 2048, generator=gen, dtype=torch.bfloat16)
    u, v = [
        cap.w.old.basis(rows[:26].double(), op[:, h * 256 : (h + 1) * 256].double())
        for h in (7, 6)
    ]
    parts, _ = cap.w.split(u, v)
    maps, _, _ = cap.operators(op, rows, parts)
    x = torch.randn(64, 4096, generator=gen, dtype=torch.bfloat16)
    values = cap.project(x, maps)
    for k, h in enumerate((7, 6)):
        z = slice(h * 256, (h + 1) * 256)
        scores = x[:, z].double() @ op[:, z].double().T @ rows[:26].double().T
        assert torch.allclose(
            values[:, k], scores - scores.mean(1, keepdim=True), atol=1e-9, rtol=0
        )
    assert torch.equal(values[:, 0] + values[:, 1], values[:, 2])
