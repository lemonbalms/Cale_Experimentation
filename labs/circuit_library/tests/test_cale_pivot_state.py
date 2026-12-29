"""Check the actual destination masks on independent synthetic channels."""

import pytest

from experiments.cale import pivot_state as p


def test_state_factorial_inputs():
    study = p.Study()
    used = {frozenset(w) for group in p.PAST for w in group}
    new = {frozenset(w) for group in study.panels() for w in group}
    assert len(new) == 192 and not new & used
    assert len(study.metadata(1)["words"]) == 128
    assert len(p.I) == 32 and len(p.REPLAYS) == 6
    assert all(p.I[t] == k for k, t in p.FIXED.items())
    assert set(study.steps) == {32, 33, 34, 36, 37, 38}
    assert p.SITES == ((-3,), (-2,), (-4, -1))


def test_every_postfilter_destination_and_local_repair():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_state_gpu as g

    y = torch.arange(64 * 10 * 8, dtype=torch.float32).reshape(64, 10, 8)
    z = g.pack(y)
    z[g.VARIABLE] = z[8].clone()
    z[9] = z[8].clone()
    z[9, :, 4:, -3] += torch.arange(1, 7).reshape(1, -1)
    z[g.VARIABLE, :, :, -1] += torch.arange(len(g.VARIABLE))[:, None, None]
    z[g.PROBES] = z[g.TARGETS].clone()
    alt, geo = g.perturb(y, 4)
    assert (geo[:, 1] == 1).all()
    expected = z.clone()
    for j, rows in enumerate(g.SOURCES):
        expected[rows, :, 4:, -3 - j] += torch.arange(1, 7).reshape(1, -1)
    assert expected.equal(g.pack(alt))

    def conv(v):
        return torch.nn.functional.conv1d(
            v, torch.ones(10, 1, 4), padding=3, groups=10
        )[:, :, :8]

    normal, changed = conv(y), conv(alt)
    for restore in (False, True):
        out, geo = g.select(normal, changed, 4, restore)
        assert torch.allclose(geo[:, :, -1], torch.ones(2, 2))
        merged = g.pack(normal).clone()
        for j, name in enumerate(p.ARMS):
            if name in p.CELLS:
                bits = name.split(".")[1]
            elif name in p.REPAIRS:
                bits = "111" if restore else ("011" if name.endswith("0") else "101")
            else:
                bits = "000"
            for k, bit in zip((-4, -3, -2, -1), bits[-1] + bits, strict=True):
                if bit == "1":
                    merged[j, :, 4:, k] = g.pack(changed)[j, :, 4:, k]
        assert merged.equal(g.pack(out))
    changed[0, 0, -1] += 1
    with pytest.raises(ValueError, match="filter leak"):
        g.select(normal, changed, 4, True)


def test_state_history_never_accepts_nonfinal_drift():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_state_gpu as g

    y = torch.zeros(64, 10, 8)
    z = g.pack(y)
    z[8].fill_(3)
    z[9] = z[8].clone()
    z[9, :, -3] += 1
    groups = [(g.VARIABLE, g.FIRST)]
    g.boundary(y, 0, 24, groups=groups)
    z[g.VARIABLE, :, -1] = 10
    g.boundary(y, 0, 32, groups=groups)
    z[6, 1, -2, 0] += 1
    with pytest.raises(ValueError, match="history drift"):
        g.boundary(y, 0, 32, groups=groups)
