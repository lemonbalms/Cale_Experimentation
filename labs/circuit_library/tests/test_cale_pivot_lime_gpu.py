"""Compare both deletion paths to explicit finite differences and actual endpoints."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_lime as p
from experiments.cale import pivot_lime_gpu as gpu
from experiments.cale import pivot_lime_path as path


def test_isolates_product_and_silu_with_distinct_synthetic_controls():
    def run(a, b):
        a, b = (torch.tensor(v, dtype=torch.float64) for v in (a, b))
        return path.split(a, b, a.sigmoid() * a * b)

    c = run([0, 1, 1, 2, 4], [2] * 5)
    assert c["curve"] > 0 and c["cross"] == c["upstream"] == 0
    x = run([0, 1, 0, 0, 1], [0, 0, 2, 3, 5])
    assert (
        abs(float(x["cross"]) - 3.65529289315) < 1e-9
        and x["curve"] == x["upstream"] == 0
    )
    u = run([1, 1, 1, 1, 2], [1] * 5)
    assert u["upstream"] > 0 and u["curve"] == u["cross"] == 0


def test_replayed_edits_match_both_directions_and_all_native_channels():
    torch.manual_seed(501)
    a, b = torch.randn(2, 6, 8, 8).bfloat16()
    vals = torch.stack((a, b, torch.nn.functional.silu(a) * b), -1)
    ids = p.columns(0)
    clean = torch.randn(6, 512).bfloat16()
    clean[:, ids] = vals[:, 0, :, 2]

    def identity(z):
        return z

    def rotate(x, y):
        return {"plus": x, "minus": y}, []

    out = gpu.evaluate(
        {"mid": clean}, ids, vals, identity, identity, clean, identity, rotate
    )
    for group, route in out["routes"].items():
        keep = p.members(group)
        cols = [ids[k] for k in keep]
        scores = route["scores"]
        assert set(route["controls"]) == set(p.EDGES)
        for side, order in p.ORIGINS.items():
            z = vals[:, [p.MASKS.index(k) for k in order]][:, :, :, 2].double()
            # Subtracting total must produce the additive prediction for either origin.
            expected = clean.clone()
            expected[:, cols] = (z[:, 1:4].sum(1) - 2 * z[:, 0])[:, keep].bfloat16()
            assert scores[side + "_total"].equal(expected)
            for term in p.TERMS:
                k = side + "_" + term
                assert route["controls"][k]["plus"].equal(
                    scores["host" if side == "native" else "switch"]
                )
                assert route["controls"][k]["minus"].equal(scores[k])
        assert route["controls"]["restore"]["plus"].equal(scores["switch"])
        assert route["controls"]["restore"]["minus"].equal(clean)
        assert clean.equal(scores["host"])
    changed, restored, _ = path.delete(clean, ids, torch.zeros(6, 8))
    assert changed.equal(clean) and restored.equal(clean)
    with pytest.raises(ValueError):
        path.delete(clean, ids, torch.full((6, 8), torch.nan))
