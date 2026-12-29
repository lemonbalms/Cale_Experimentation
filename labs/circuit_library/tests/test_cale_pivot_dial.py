import numpy as np
import pytest

from experiments.cale import pivot_dial as p


def test_new_groups_and_heldout_anchor():
    groups = [p.TASK.sample(), *p.previous.panels(), *p.panels()]
    assert (
        sum(map(len, groups)) == len({frozenset(w) for g in groups for w in g}) == 600
    )
    assert p.inputs()["base"]["start"] == [48, 48]
    assert all(p.ANCHOR[0] != group[0][0] for group in p.TEMPLATES)
    assert all(set(w).isdisjoint(p.TASK.DONOR) for g in p.panels() for w in g)


def test_force_label_and_scoring_direction():
    x = {
        k: {f: np.ones((96, 2)) for f in ("native", "other", "gap", "target_gap")}
        for k in p.TAGS
    }
    for t, k in enumerate(("first", "last")):
        x[k]["native"][:, 1 - t] = 0
        x[k]["other"][:, t] = 0
        x[k]["gap"][:, 1 - t] = 0
        x[k]["target_gap"][:, t] = 0
    r = p.terms(x, np.tile([-1, 1], (96, 1)))
    assert len(r) == 64 and all(
        np.min(a) == 1
        for k, (a, _) in r.items()
        if k.split(".")[0] in ("write", "joint", "sign")
    )


def test_blind_projection_is_independent_of_all_other_rows_and_is_invertible():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_dial_gpu as m

    center = torch.full((8, 2, 6), 3.0, dtype=torch.double)
    d = torch.arange(96, dtype=torch.double).reshape(8, 2, 6) + 1
    axis = center, d
    x = torch.stack((center, center - d, center + d, center + 2 * d))
    z, a = m.interventions(x, axis)
    assert a.tolist() == [0, -1, 1, 2]
    assert m.interventions(z["mirror"], axis)[0]["mirror"].equal(x)
    assert z["restore"].equal(x) and z["erase"].eq(3).all()
    for i, v in enumerate(x):
        alone, coeff = m.interventions(v[None], axis)
        assert coeff.item() == a[i].item()
        assert all(alone[k][0].equal(t[i]) for k, t in z.items())
    for name, q in (("first", -0.5), ("last", 0.5)):
        assert (z[name] == center + q * d).all()
    for tag in ("rot+", "rot-"):
        y = z[tag] - x
        assert (y * d).sum() == 0 and y.square().sum() == (
            z["mirror"] - x
        ).square().sum()


def test_local_oracle_never_crosses_lexical_conditions():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_dial_gpu as m

    h = torch.arange(4 * 32 * 4, dtype=torch.float32).view(4, 32, 4).repeat(16, 1, 1)
    m.boundary(h, 15, 12, (torch.zeros(8, 4).double(), torch.ones(8, 4).double()))
    assert torch.equal(h[4:8, 4:12], h[[1, 0, 3, 2], 4:12])
    m.boundary(h, 19, 12, None)
    assert torch.equal(h[40:44], h[:4])
    m.boundary(h, 27, 12, None)
    assert torch.equal(h[36:40], h[:4])
