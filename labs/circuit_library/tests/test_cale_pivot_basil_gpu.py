"""Regression tests for intervention size when later controls diverge."""

import pytest

torch = pytest.importorskip("torch")
from test_cale_pivot_thyme_gpu import TestLayerStub

from experiments.cale import pivot_basil_gpu as g


def test_actual_and_single_site_controls_preserve_original_outputs():
    torch.manual_seed(549)
    x, y = torch.randn(2, 24, 128, dtype=torch.bfloat16)
    donor = torch.randn_like(x).double()
    moves = {}
    for variant in g.plan.old.VARIANTS:
        actual = g.calibrated(x, y, donor, variant, moves)
        assert actual.equal(g.prior.replace(x, y, donor, variant))
    with pytest.raises(ValueError, match="missing treatment"):
        g.calibrated(x, y, donor, "plus", {})


def test_divergent_downstream_origins_do_not_rescale_the_null():
    x = torch.ones(4, 32, dtype=torch.bfloat16)
    donor = 2 * x.double()
    moves = {}
    for variant, origin in zip(
        g.plan.old.VARIANTS, (2 * x, 9 * x, -3 * x), strict=True
    ):
        y = g.calibrated(x, origin, donor, variant, moves)
        moves[variant] = y.double() - origin.double()
    assert (g.prior.replace(x, 9 * x, donor, "plus") - 9 * x).norm() > 5 * moves[
        "actual"
    ].norm()
    assert moves["plus"].equal(-moves["minus"])
    gram = torch.tensor(g.prior.geometry(moves, [torch.ones(4, dtype=torch.bool)]))
    assert gram[0, :, 0, 1:].abs().max() == 0
    assert (gram.diagonal(dim1=-2, dim2=-1) == 32).all()


def test_two_real_forward_steps_keep_treatment_and_clamp(monkeypatch):
    monkeypatch.setattr(g.prior.port.st, "forward", lambda layer, batch, x: layer(x))
    x = torch.ones(6, 4, 8)
    native = {"a": x[:, -1], "m": 4 * x[:, -1]}
    donor = {"a": 2 * x[:, -1], "m": 5 * x[:, -1]}
    model = TestLayerStub()
    moves = {}
    for variant in g.plan.old.VARIANTS:
        out, z = g.prior.drive(
            model,
            None,
            x,
            38,
            "am",
            variant,
            native,
            donor,
            moves,
            transform=g.calibrated,
        )
        assert (out[:, :-1] == 6).all()
        if variant == "actual":
            assert (z == 8).all()
        else:
            assert (moves["38m"][variant].abs() == 1).all()
            assert z.equal(out[:, -1] + moves["38m"][variant])
    for variant in g.plan.old.VARIANTS:
        _, z = g.prior.drive(
            model,
            None,
            x * 2,
            38,
            "cut",
            variant,
            native,
            donor,
            {},
            transform=g.calibrated,
        )
        assert (z == 7).all()
