import pytest

from experiments.cale import pivot_spectrum as s


def test_rank_one_and_centered_counterexamples():
    torch = pytest.importorskip("torch")
    d = torch.ones(7, 128, dtype=torch.float64)
    w = torch.eye(2048, 128) * 2
    out = s.analyze(d, w)
    assert out["rms_gain"] == 2 and out["before"]["mean_fraction"] == 1
    assert out["after"]["modes_for_99pct"] == 1
    assert out["before"]["channels_for_90pct"] == 116
    assert out["output_fraction_of_input_rank_one"] == pytest.approx(1)
    d[1::2] = -1
    d[6] = 0
    assert s.describe(d)["mean_fraction"] == 0
    with pytest.raises(ValueError, match="signal"):
        s.describe(d * 0)
    with pytest.raises(ValueError, match="shape"):
        s.analyze(d[:6], w)


def test_only_reproducible_fingerprints_and_energy_summaries():
    p = s.p
    summary = p.preflight.read(p.ROOT / "pivot-spectrum.json")
    report = p.preflight.read(p.ROOT / "pivot-message.json")
    assert summary["direction_sha256"] == report["artifact"]["sha256"]
    assert (
        summary["weight_sha256"]
        == p.previous.prev.projection()["heads"][3]["block_sha256"]
    )
    assert summary["plan"] == report["plan"] == p.lab_plan.digest(p.PLAN)
    assert summary["before"]["squared_norm"] == pytest.approx(
        report["artifact"]["norm"] ** 2
    )
    for row in [summary["before"], summary["after"]]:
        for key in ("site_fractions", "mode_fractions"):
            assert (
                len(row[key]) == 7
                and min(row[key]) >= 0
                and sum(row[key]) == pytest.approx(1)
            )
        assert 0 <= row["mean_fraction"] <= 1 and 1 <= row["modes_for_99pct"] <= 7
    assert 0 <= summary["output_fraction_of_input_rank_one"] <= 1
    assert summary["rms_gain"] ** 2 == pytest.approx(
        summary["after"]["squared_norm"] / summary["before"]["squared_norm"]
    )
