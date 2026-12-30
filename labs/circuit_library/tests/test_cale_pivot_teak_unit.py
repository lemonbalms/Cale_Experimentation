"""Check the extracted sub-operator, including offline loading and error accounting."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
u = pytest.importorskip("experiments.cale.pivot_teak_unit")
r = pytest.importorskip("experiments.cale.pivot_teak_replay")


def test_reload_matches_full_branch_when_other_products_are_zero(tmp_path):
    ids = [2, 25, 49, 66, 70, 123, 291, 511]
    projections = {}
    for key in ("gate_proj", "up_proj", "down_proj"):
        w = torch.zeros((512, 2048), dtype=torch.bfloat16)
        for i, j in enumerate(ids):
            w[j, i] = 1
        projections[key] = SimpleNamespace(weight=w.T if key == "down_proj" else w)
    expert = SimpleNamespace(**projections)
    weights = r.extract(expert, ids)
    assert sum(v.numel() for v in weights.values()) == 49152
    x = torch.ones((3, 2048), dtype=torch.bfloat16)
    y, z, out = [tmp_path / k for k in ("unit", "x", "out")]
    u.save_file(weights, y)
    u.save_file({"x": x}, z)
    u.run(y, z, out, "cpu")
    v = u.load_file(out)
    ref = torch.nn.functional.silu(x @ expert.gate_proj.weight.T) * (
        x @ expert.up_proj.weight.T
    )
    assert (ref @ expert.down_proj.weight.T).equal(v["output"])
    assert r.metrics(ref[:, ids], v["mid"])["exact"] == 3
    padded = u.forward(weights, x, ids, rows=64)
    assert all(padded[k].equal(a) for k, a in v.items())
    for bad in (ids[:7], [1] * 8, [*ids[:7], 512]):
        with pytest.raises(ValueError, match="distinct"):
            u.forward(weights, x, bad)
    with pytest.raises(ValueError, match="row grid"):
        u.forward(weights, x, ids, rows=1)
    with pytest.raises(ValueError):
        u.run(y, z, out, "cpu")


def test_fractional_error_does_not_get_marked_exact():
    orig = torch.tensor([[1.0, 0.0], [0.0, 2.0]], dtype=torch.bfloat16)
    changed = orig.clone()
    changed[0, 1] = 0.125
    stats = r.metrics(orig, changed)
    assert stats["exact"] == 1 and stats["rows"] == 2 and stats["worst"] == 0.125
    with pytest.raises(ValueError):
        u.forward({}, orig)


def test_replay_uses_verified_model_hooks():
    assert callable(r.study.pine.old.alder.s.project)
    assert callable(r.g.base.g.st.forward)
    assert callable(r.g.base.g.port.compute)
    assert r.FRAMES == tuple(i for i in range(8, 40) if i % 8 < 2)
