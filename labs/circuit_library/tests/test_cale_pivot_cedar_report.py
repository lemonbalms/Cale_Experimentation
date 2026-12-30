import base64
import hashlib

import numpy as np
import pytest

from experiments.cale import pivot_cedar_report as m


def test_known_bf16_payload_checked_before_reconstruction():
    raw = b"\x80\x3f\x00\xc0" * (32 * 2048)
    row = {"clean": base64.b64encode(raw), "digest": hashlib.sha256(raw).hexdigest()}
    x = m.unpack(row)
    assert (x[:, ::2] == 1).all() and (x[:, 1::2] == -2).all()
    with pytest.raises(ValueError):
        m.unpack({**row, "digest": "a" * 64})


def test_regularization_suppresses_noise_in_clean_state_and_preserves_means():
    rng = np.random.default_rng(426)
    x = rng.normal(size=(80, 30)) * np.geomspace(0.01, 10, 30)
    mean = rng.normal(size=(5, 30))
    d = rng.normal(size=(3, 30))
    w, c = m.fit(x, mean, d)
    all_rows = np.vstack([mean, *w.values()])
    for k in w:
        np.testing.assert_allclose(w[k] @ mean.T, 0, atol=1e-9)
        np.testing.assert_allclose(c[k] @ all_rows.T, 0, atol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(w[k], axis=1), 1)
        assert ((w[k] * d).sum(1) > 0).all()
    assert (
        np.linalg.norm(x @ w["tight"].T)
        < np.linalg.norm(x @ w["ridge"].T)
        < np.linalg.norm(x @ w["mean"].T)
    )
    with pytest.raises(ValueError):
        m.fit(x, mean * 0, d)
