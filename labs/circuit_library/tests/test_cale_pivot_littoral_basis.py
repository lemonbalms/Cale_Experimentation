"""Analytic checks for signed position contributions and split isolation."""

import numpy as np
import pytest

from experiments.cale import pivot_littoral_basis as b

p = b.p


def test_basis_predicts_the_actual_four_signed_reads_without_mixing_items():
    rng = np.random.default_rng(658)
    weights = rng.random((3, len(b.KEYS), 2, 64))
    weights /= weights.sum(-1, keepdims=True)
    v = rng.normal(size=(3, 2, 64))
    terms = b.predict(weights, v)
    result = b.regions(terms)
    assert result.shape == (3, 2, len(p.PAIRS))
    for i, (k, s) in enumerate(p.PAIRS):
        values = v.copy()
        values[..., list(set(range(64)) - set(p.SITES[s]))] = 0

        def read(key, query, values=values):
            attention = weights[:, b.KEYS.index(key), query, :]
            return np.einsum("bp,bsp->bs", attention, values)

        expected = read(k, 0) - read("none", 0) - read(k, 1) + read("none", 1)
        np.testing.assert_allclose(result[..., i], expected, atol=1e-12)
    assert np.abs(terms[..., 0, :]).max() == 0
    weights[0, 0, 0] = 0
    with pytest.raises(ValueError, match="mass"):
        b.predict(weights, v)


def test_winner_uses_both_edits_without_using_second_block():
    d = np.zeros((16, 96, 2, 41))
    d[:, :, 0, 0] = 100
    d[:8, :, :, 10:12] = 1
    d[8:, :, :, 40] = 1e6
    assert b.ranking(d)[:2] == [33, 34]
    assert b.errors(d, -d)["relative"] == 2
    assert b.errors(d, 0 * d)["relative"] is None
    d[1, 1, 0, 0] = np.inf
    with pytest.raises(ValueError, match="placement"):
        b.ranking(d)
