"""A nonlinear suffix can amplify earlier information even when future gates close."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import duet_ops as op
from experiments.cale import duet_route as d


def initial():
    x = torch.zeros(1, 94, 1, dtype=torch.float64)
    y = x.clone()
    y[:, 55] = 1
    return x, y


def test_legacy_and_arbitrary_paths_preserve_suffix_and_replace_u():
    paths = d.legacy() | {
        "pair": d.select([27, 31]),
        "drop": d.select([27, 31], "0", "1"),
    }
    chain = op.Routes(*initial(), paths)

    def forward(z):
        out = z.clone()
        out[:, 93] = 2 * z[:, 93] + z[:, 55]
        out[:, 55] = z[:, 55] + 1
        return out

    for i in d.LAYERS:
        chain.advance(i, forward)
    results = chain.finish()
    for k, key in paths.items():
        expected = 0
        for n, char in enumerate(key):
            expected = 2 * expected + n + int(char)
        assert results[k][0, 93].item() == expected
    assert torch.equal(results["l"], results["undo.l"])
    assert torch.equal(results["u1"], results["undo.u1"])


def test_cannot_cross_earlier_or_skip_a_layer():
    a, b = initial()
    model = op.Routes(a, b, d.legacy())
    with pytest.raises(ValueError, match="out of order"):
        model.advance(26, lambda z: z)
    with pytest.raises(ValueError, match="truncated"):
        model.finish()
    b[:, 54] = 1
    with pytest.raises(ValueError, match="earlier"):
        op.splice(a, b)
    for seq in ([24], [40], [27, 27]):
        with pytest.raises(ValueError, match="layer set"):
            d.select(seq)
