"""Exercise the entire local screen against a controlled two-pointer attention."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_littoral_probe as m


def test_basis_detects_wrong_coordinate_or_extra_signal():
    x = torch.zeros((1, 64, 512), dtype=torch.bfloat16)
    a = m.identity(x)
    for part in a.chunk(2, -1):
        assert m.decode(part).equal(torch.eye(64).unsqueeze(0))
    a[:, 0, 17 + 64] = 0
    with pytest.raises(ValueError, match="permuted"):
        m.decode(a[:, :, :256])
    with pytest.raises(ValueError, match="permuted"):
        m.decode(a[:, :, 256:] + 1)


def test_exact_position_readout_in_known_two_pointer_circuit(monkeypatch):
    # A key at 60 toggles whether Q0 or Q1 reads the changed V at 63.
    def source(bit):
        q = torch.zeros(1, 8192, dtype=torch.bfloat16)
        q[:, 0] = bit
        k = torch.zeros(1, 64, 512, dtype=torch.bfloat16)
        k[:, 60] = bit
        v = torch.zeros_like(k)
        v[:, 63, 0] = bit * 2
        return {"k": k, "v": v, "q": q}

    def replay(att, origin, donor, mask, off):
        assert mask == 12
        q = origin["off"][off]
        assert m.prior.gate(q).sigmoid().eq(1).all()
        target = 63 if int(q[0, 0]) ^ int(donor["k"][0, 60, 0]) else 40
        return donor["v"][:, target, :256].repeat(1, 16)

    monkeypatch.setattr(m.attn, "replay", replay)
    axis = torch.zeros((1, 2, 256), dtype=torch.double)
    axis[0, :, 0] = torch.tensor([3.0, -2.0])
    data = m.measure(None, source(0), source(1), axis)
    native = {k: a.numpy() for k, a in data.items()}
    est = m.basis.predict(native["probability"], native["value"])
    direct = native["single"]
    assert direct.shape == (1, 2, 2, 3, 2, 41)
    for h, scale in enumerate((3, -2)):
        for stage, gain in enumerate((1, 0.5)):
            effect = scale * gain * 4
            assert est[0, h, stage, 1, 63] == effect
            assert np.all(direct[0, h, stage, 0, :, 60 - 23] == effect)
            assert np.all(direct[0, h, stage, 1, :, 63 - 23] == effect)
            # Disjoint K and V sites cannot carry the change together.
            assert not direct[0, h, stage, 2, 0].any()
            assert np.count_nonzero(direct[0, h, stage, 2, 1]) == 2
    assert np.array_equal(direct[:, :, :, 1, 0], est[:, :, :, 1, 23:])


def test_anchor_matching_checks_head_and_query_order():
    n = len(m.p.CORNERS)
    row = {"local": {str(h): np.arange(2 * n).reshape(2, n, 1) * h for h in m.p.HEADS}}
    ix = [
        m.p.CORNERS.index((q, 0, k, v))
        for k in m.p.BINARY
        for v in m.p.BINARY
        for q in (0, 1)
    ]
    anchor = np.stack([row["local"][str(h)][:, ix, :] for h in m.p.HEADS]).transpose(
        3, 0, 1, 2
    )
    m.bind_anchor(anchor, row)
    with pytest.raises(ValueError, match="anchor"):
        m.bind_anchor(anchor[:, ::-1], row)
