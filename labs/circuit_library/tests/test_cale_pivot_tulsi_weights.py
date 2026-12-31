import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_tulsi_weights as w


@pytest.mark.parametrize("shape", [(64, 17), (11, 64, 13)])
def test_true_weight_edit_controls_and_byte_restoration(shape):
    rng = torch.Generator().manual_seed(52)
    v = torch.randn(4, 64, generator=rng).double()
    matrix = torch.randn(*shape, generator=rng).bfloat16()
    before = matrix.clone()
    readings = {}
    stats = w.experiment(matrix, v, lambda k: readings.update({k: matrix.clone()}))
    assert w.valid(stats)
    assert (
        matrix.equal(before)
        and matrix.equal(readings["before"])
        and matrix.equal(readings["after"])
    )
    a = v @ before.double()
    assert (v @ readings["remove"].double()).norm() < 0.01 * a.norm()
    for k in ("plus", "minus"):
        assert (v @ (before.double() - readings[k].double())).norm() < 0.01 * a.norm()
    with pytest.raises(RuntimeError, match="interrupt"):

        def stop(k):
            if k == "plus":
                raise RuntimeError("interrupt")

        w.experiment(matrix, v, stop)
    assert matrix.equal(before)


def test_rejects_rank_loss_before_mutation():
    with pytest.raises(ValueError, match="independent"):
        w.basis(torch.ones(4, 64))
