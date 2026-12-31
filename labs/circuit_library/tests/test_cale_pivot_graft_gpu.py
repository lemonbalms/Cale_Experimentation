"""Check edits and transplants with a known decomposition before model replay."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_graft_gpu as gpu

p = gpu.p


def test_all_masks_and_same_donor_restore_the_home_signal():
    gen = torch.Generator().manual_seed(688)
    x, y = torch.randn(2, 64, 256, dtype=torch.bfloat16, generator=gen)
    basis = torch.eye(256, dtype=torch.float64)[:, :25]
    parts = gpu.previous.parts(x, y)
    d = parts[-1]
    grid, signal = gpu.choices(x, y, {"same": d, "novel": -d, "cross": d / 2}, basis)
    assert d.equal(signal)
    assert grid["sameP"].equal(x) and grid["sameN"].equal(grid["flip"])
    assert grid["novelN"].equal(x) and grid["novelP"].equal(grid["flip"])
    assert grid["drop15"][:, :25].count_nonzero() == 0
    for i, k in enumerate(p.MASKS):
        left = sum(
            (v[:, :25] for j, v in enumerate(parts) if not (i >> j) & 1),
            start=torch.zeros(64, 25, dtype=torch.float64),
        )
        assert grid[k][:, :25].equal(left.bfloat16())
        assert grid[k][:, 25:].equal(x[:, 25:])
    with pytest.raises(ValueError, match="reversed endpoints"):
        gpu.choices(x, y, {"same": d, "novel": d, "cross": d + 1}, basis)


def test_matched_displacements_and_weight_repair(tmp_path):
    gen = torch.Generator().manual_seed(689)
    x, y, a, b = torch.randn(4, 64, 4096, dtype=torch.bfloat16, generator=gen)
    w = torch.randn(2048, 4096, dtype=torch.bfloat16, generator=gen)
    letters = torch.randn(58, 2048, dtype=torch.bfloat16, generator=gen)
    maps, _ = gpu.previous.maps(w, letters, tmp_path, 0)
    u = maps[7][1]
    mask = gpu.ablate(w, u)
    assert not mask.equal(w)
    d = gpu.previous.parts(gpu.columns(x), gpu.columns(y))[-1]
    other = gpu.previous.parts(gpu.columns(a), gpu.columns(b))[-1]
    grid, s, ds = gpu.project(
        w, mask, x, y, {"same": d, "novel": other, "cross": -other}, u
    )
    assert d.equal(s) and tuple(grid) == p.NAMES
    assert grid["sameP"].equal(grid["native"]) and grid["sameN"].equal(grid["flip"])
    assert grid["crossP"].equal(grid["novelN"])
    for k in p.MATCH:
        start = grid["native" if k.startswith("home") else "cut"].double()
        length = torch.tensor(ds[k], dtype=torch.float64)
        assert ((length[:, 2] / length[:, 0] - 1).abs() < p.LIMIT).all()
        assert (grid[k].double() - start).norm(dim=-1).equal(length[:, 2])
    for i in range(p.HOLDOUT):
        assert gpu.donors_for(i ^ 1) == {k: j ^ 1 for k, j in gpu.donors_for(i).items()}
