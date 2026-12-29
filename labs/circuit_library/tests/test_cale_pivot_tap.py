"""Probe distinct time lags with impulse responses before using trained weights."""

import pytest

from experiments.cale import pivot_tap as p


def test_tap_cohort_keeps_all_controls():
    study = p.Study()
    old = {frozenset(w) for g in p.PAST for w in g}
    sample = {frozenset(w) for g in study.panels() for w in g}
    assert len(sample) == 192 and old.isdisjoint(sample)
    assert len(p.I) == 32 and len(study.metadata(0)["words"]) == 128
    assert all(p.I[tag] == i for i, tag in p.REF.items())
    assert study.REPLAYS == tuple(
        ("restore." + k, k) for k in ("clean", "first", "pair")
    )


def test_all_four_zero_lags_have_the_right_impulse_response():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_tap_gpu as g

    torch.manual_seed(425)
    with torch.inference_mode():
        conv = torch.nn.Conv1d(12, 12, 4, padding=3, bias=False, groups=12).bfloat16()
        weight = conv.weight.clone()
        bank, info = g.bank(conv, 4, weight)
        assert info["restore"] == info["base"]
        assert all(
            abs(info[k]["size"] / info["lag1"]["size"] - 1) < 0.03
            and abs(info[k]["cos"]) < 0.03
            for k in p.MATCHED
        )
        x = torch.zeros(64, 12, 11, dtype=torch.bfloat16)
        x[:, :, 4] = 1
        for i, name in enumerate(p.ZERO):
            y = bank[name](x)
            assert torch.count_nonzero(y[:, 4:, 4 + i]) == 0
            keep = [4 + k for k in range(4) if k != i]
            assert y[:, :, keep].equal(conv(x)[:, :, keep])
        x.normal_()

        def run(kernel, y):
            return torch.nn.functional.silu(kernel(y)[:, :, : y.shape[-1]])

        out, d, e = g.apply(conv, bank, 4, x, run)
        assert weight.equal(conv.weight)
        for edit, ids in g.ROWS.items():
            assert g.pack(out)[ids].equal(g.pack(run(bank[edit], x))[ids])
        assert not d[-1].any() and (d[:-1] > 0).all() and (e > 0).all()
        bank["lag1"] = conv
        with pytest.raises(ValueError, match="lag-one transmission"):
            g.apply(conv, bank, 4, x, run)
        with pytest.raises(ValueError, match="filter identity"):
            g.bank(conv, 4, weight + 1)
