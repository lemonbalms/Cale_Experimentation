import pytest

from experiments.cale import pivot_vcontrol as p


def test_value_controls_exclude_the_previous_panels():
    study = p.Study()
    old = {frozenset(w) for a in p.PAST for w in a}
    fresh = {frozenset(w) for a in study.panels() for w in a}
    assert len(fresh) == 192 and not fresh.intersection(old)
    assert len(study.metadata(1)["words"]) == 128
    assert len(p.I) == 32 and list(p.I.values()) == list(range(32))


def test_displaced_and_rotated_signals_match_each_direction_and_restore_v():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_vcontrol_gpu as g

    z = torch.zeros(32, 2, 18, 8, dtype=torch.float64)
    z[0, 0, -3] = torch.arange(8)
    z[4].copy_(z[0])
    z[8, :, -3] = 1
    z[9, :, -3] = 2
    z[9, 1, -3] = 3
    h = z.flatten(0, 1)
    g.boundary(h, 0, 24)
    x = g.hybrid(h)
    assert g.pack(x)[g.SOLO[0], :, -3].equal(z[8, :, -3])
    assert g.calibrate(h).equal(torch.stack((torch.full((8,), 0.5), torch.arange(8))))
    blocked, stats = g.transform(x, 4, False)
    y, again = g.transform(x, 4, True)
    assert stats.equal(again) and tuple(stats.shape) == (3, 2, 4, 3)
    assert torch.allclose(stats[..., 1], torch.ones_like(stats[..., 1]), atol=1e-6)
    assert (stats[..., 2].abs() < 1e-6).all()
    y, b = g.pack(y), g.pack(blocked)
    assert y[:, :, :, :4].equal(g.pack(x)[:, :, :, :4])
    assert y[g.PROBES].equal(y[[9, 0, 8]])
    assert b[g.PROBES].equal(y[[6, 20, 10]])
    assert y[20, :, -3, 4:].equal(z[0, :, -3, 4:].flip(0))
    assert y[31, :, -3, 4:].equal(z[0, :, -3, 4:].mean(0).expand(2, -1))
    for rows, source, target in ((g.OPEN, 8, 9), (g.SOLO, 8, 9), (g.NATIVE, 0, 0)):
        delta = z[target, :, -3, 4:] if source else z[0, :, -3, 4:].flip(0)
        delta = delta - z[source, :, -3, 4:]
        for row, site in zip(rows[1:3], (-4, -2), strict=True):
            assert (y[row, :, site, 4:] - z[source, :, site, 4:]).equal(delta)
            assert y[row, :, -3, 4:].equal(z[source, :, -3, 4:])
    z[30, 0, -1] = 7
    with pytest.raises(ValueError, match="recovery"):
        g.boundary(h, 0, 32)
