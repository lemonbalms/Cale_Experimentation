import numpy as np
import pytest

from experiments.cale import pivot_path as p


def test_preregistration_budget_and_no_direction_pooling():
    x = {
        t: {k: np.zeros((96, 4, 2)) for k in ("native", "other", "gap", "target_gap")}
        for t in p.ARMS
    }
    x["prefix"]["other"][:, 1, 0] = 1
    z = p.terms(x)
    assert 0 < len(z) <= 128
    assert (
        z["source.prefix.0.wins"][0].min() == 1
        and z["source.prefix.1.wins"][0].max() == 0
    )
    out = {k: {"pass": not k.startswith("route.")} for k in z}
    assert [k for k, b in p.verdict(out).items() if not b] == ["route", "full", "tail"]


def test_exchange_and_readout_partition():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_path_gpu as gpu

    h = torch.arange(8 * 30 * 2 * 6, dtype=torch.float32).view(8, 30, 2, 6)
    e = 9
    patch = {k: gpu.source(h, e, k) for k in p.SOURCE}
    v = patch["prefix"] - h
    assert (patch["bridge"] - h + patch["cue"] - h).equal(v)
    assert torch.equal(patch["undo"], h)
    for t in ("rot+", "rot-"):
        a = patch[t] - h
        assert (v * a).sum() == 0 and a.square().sum() == v.square().sum()
    assert v[2:4, e - 8 : e].count_nonzero() == v.count_nonzero() == 2 * 8 * 12
    assert gpu.keep(h, h + 1, e, "data").sub(h).sum() == 2 * 11 * 12
    assert gpu.keep(h, h + 1, e, "tail").sub(h).sum() == 2 * 7 * 12
    b = {"clean": h}
    gpu.branch(b, e, 15)
    b["prefix"] = h + 1
    gpu.branch(b, e, 19)
    assert (b["data"] - h + b["tail"] - h).equal(b["post"] - h)


def test_hook_copies_only_active_rows_at_named_layers():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_path_gpu as gpu

    for linear in (False, True):
        d = {}
        z = torch.zeros(8, 32, 6)
        for k, v in (("clean", z), ("prefix", z + 1)):
            assert gpu.transfer(k, linear, 10, d)(None, None, v) is None
        for k in p.ROUTES:
            expected = k in ("send", "hold") or k.endswith(
                "linear" if linear else "full"
            )
            orig = z + int(k.startswith("hold"))
            v = gpu.transfer(k, linear, 10, d)(None, None, (orig, 17))
            if not expected:
                assert v is None
            else:
                assert v[1] == 17 and v[0].equal(gpu.keep(orig, 1 - orig, 10, "post"))
