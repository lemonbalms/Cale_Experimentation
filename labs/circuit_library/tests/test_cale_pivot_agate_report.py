import numpy as np
import pytest

from experiments.cale import pivot_agate_report as r


def test_nullspace_preserves_mean_and_bound_is_tight():
    rng = np.random.default_rng(423)
    m = {k: rng.normal(size=(16, 2, 2048)) for k in ("clean", "held", "live")}
    result = r.make_axes(m, rng.normal(size=8192))
    x = m["clean"].reshape(32, 2048)
    q = np.linalg.qr(x.T)[0]
    for key, (v, ctrl) in result["vectors"].items():
        assert np.linalg.norm(v) == pytest.approx(1)
        assert np.linalg.norm(ctrl) == pytest.approx(1)
        assert np.max(abs(x @ ctrl)) < 1e-10
        if key != "original_axis":
            assert np.max(abs(x @ v)) < 1e-10
        for w, _ in result["vectors"].values():
            assert abs(np.dot(w, ctrl)) < 1e-10
    for k in ("held", "live"):
        gap = (m["clean"] - m[k])[:4]
        z = (gap[:, 0] - gap[:, 1]).mean(0) / 2
        best = np.linalg.norm(z - q @ (q.T @ z)) * 2 * r.RADIUS
        assert result["upper_bound"][k] == pytest.approx([best, 2 * best])
        assert result["diagnostic"][k]["expected_change"][k] == pytest.approx(best)


def test_rejects_collapsed_state_basis():
    with pytest.raises(ValueError, match="dependent"):
        r.span([np.ones(20)] * 2)
