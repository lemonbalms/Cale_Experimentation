"""Check exact corners, independent donor signs, quantized control sizes and edits."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_parity_gpu as gpu
from experiments.cale import pivot_parity_verify as verify

p = gpu.p


def test_all_crossed_corners_restore_without_moving_the_prompt():
    g = torch.Generator().manual_seed(682)
    x, y = torch.randn(2, 64, 256, dtype=torch.bfloat16, generator=g)
    m, q, l, d = gpu.parts(x, y)
    assert torch.equal(gpu.parts(y, x)[3], -d) and torch.equal(gpu.opposite(d), -d)
    assert torch.equal(gpu.opposite(l), -l) and torch.equal(gpu.opposite(q), q)
    assert torch.equal(gpu.opposite(m), m)
    a, delta = gpu.choices(x, y, d, lambda u: u)
    assert delta.equal(d) and a["borrow"].equal(x) and a["reverse"].equal(a["flip"])
    assert a["query"].equal((y.double() + 2 * d).to(x.dtype))
    assert a["layout"].equal((gpu.opposite(x).double() + 2 * d).to(x.dtype))
    assert a["readCut"].equal(a["cut"]) and a["restFlip"].equal(x)
    assert a["same"].equal(gpu.opposite(y))


def test_joint_intervention_has_exact_same_basis_and_dose_accounting(tmp_path):
    g = torch.Generator().manual_seed(687)
    x, y, other, othercue = torch.randn(4, 64, 4096, dtype=torch.bfloat16, generator=g)
    w = torch.randn(2048, 4096, dtype=torch.bfloat16, generator=g)
    rows = torch.randn(58, 2048, dtype=torch.bfloat16, generator=g)
    maps, _ = gpu.maps(w, rows, tmp_path, 0)
    d = gpu.parts(other, othercue)[-1]
    z, s, a = gpu.project(w, x, y, d, maps)
    t = gpu.project(w, y, x, -d, maps)[1]
    assert tuple(z) == p.NAMES and z["native"].equal(gpu.base.project(w, x)[0])
    for h, ids in p.GROUPS.items():
        verify.verify_corners(s[h], t[h])
        columns = gpu.base.columns(list(ids))
        for key, src in (
            ("cue", y),
            ("order", gpu.opposite(x)),
            ("same", gpu.opposite(y)),
        ):
            heads = gpu.base.exchange(x, src, columns)
            assert z[h + "." + key].equal(gpu.base.project(w, heads)[0])
        for k in p.MATCH:
            sizes = torch.tensor(a[h][k], dtype=torch.float64)
            assert ((sizes[:, 2] / sizes[:, 0] - 1).abs() < p.LIMIT).all()
            assert torch.equal(
                sizes[:, 2],
                (z[h + "." + k].double() - z["native"].double()).norm(dim=-1),
            )
