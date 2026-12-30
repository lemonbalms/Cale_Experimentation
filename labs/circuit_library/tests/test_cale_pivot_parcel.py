import json

import pytest

from experiments.cale import pivot_parcel as p


def test_independent_of_discovery_shares_weave():
    assert json.loads((p.ROOT / "pivot-parcel-inputs.json").read_text()) == p.spec()
    assert (
        p.spec()["pairs"]
        == p.shared.spec()["pairs"]
        != p.shared.prev.prev.spec()["pairs"]
    )
    assert len(p.ARMS) == len(set(p.ARMS)) == 29


def test_reversing_combined_is_the_complement():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_parcel_gpu as gpu

    x = t.tensor([[3, 1], [8, 2]])
    g = t.tensor([[5, 7], [6, 9]])
    c, d = gpu.factorial(t.mul, x, g)
    assert c.tolist() == [[18, 9], [40, 14]]
    assert d.equal(c.flip(0))


def test_mixed_control_rows_cannot_change_across_studies():
    pytest.importorskip("torch")
    from experiments.cale import pivot_parcel_gpu as gpu

    a = dict(
        zip(("native.clean", "native.swap", "gate", "core"), range(4), strict=True)
    )
    b = dict(zip(("native.clean", "native.swap", "0.w", "0.z"), range(4), strict=True))
    assert gpu.overlap(a, b)
    b["0.w"] = 3
    assert not gpu.overlap(a, b)
