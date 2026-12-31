import numpy as np
import pytest

from experiments.cale import pivot_readstage_precision as v


def test_round_half_to_even_and_across_a_power_of_two():
    a = np.array(
        [0, 1, 1 + 1 / 256, 1 + 3 / 256, 2 - 1 / 256, 2 + 1 / 128, 2 + 3 / 128]
    )
    b = np.array([0, 1, 1, 1 + 1 / 64, 2, 2, 2 + 1 / 32])
    for sign in (-1, 1):
        assert np.array_equal(v.rounded(sign * a), sign * b)


def test_retrieval_uses_two_weight_rows_only():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_readstage_gpu as g

    layer = t.nn.Linear(16, 50, bias=True).bfloat16()
    x = t.randn(64, 1, 16, dtype=t.bfloat16)
    ids = t.arange(64).remainder(29)[:, None]
    observed = g.readout(layer, dict.fromkeys(g.p.ARMS, x), ids)
    true = layer.double()(x.double())[:, 0]
    assert t.equal(observed[0, :, 1], true[:, 32])
    assert t.equal(observed[0, :, 0], true.gather(1, ids)[:, 0])


def test_calculation_distinguishes_corrections_from_equal_error_counts():
    a = {k: np.array([1.0, -1.0]) for k in v.p.ARMS}
    b = {k: x.copy() for k, x in a.items()}
    a["7"] = np.array([1.0, 1.0])
    b["7"] = np.array([-1.0, -1.0])
    z = v.measure(a, b, np.ones(2, dtype=bool))["pair"]
    assert (z["base"], z["fixedTruth"], z["rescued"], z["introduced"]) == (1, 1, 1, 1)


def test_readout_summary_uses_recorded_inputs():
    p = v.p.ROOT / "PIVOT_READSTAGE_PRECISION.md"
    if (v.p.ROOT / "pivot-readstage.json").is_file():
        assert p.read_text() == v.render(v.p.ROOT)
    assert p.read_text().count("| ko | pair |") == 2
