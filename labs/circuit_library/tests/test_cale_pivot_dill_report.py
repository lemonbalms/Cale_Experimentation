import numpy as np

from experiments.cale import pivot_dill_report as d


def test_crossed_contrasts_and_clamp_direction():
    c = {k: 0 for k in d.p.ARMS}
    c.update(xx=5, xy=1, yx=3, yy=8, libD=-4, libB=2, fixD=-1, fixB=1)
    v = d.effects(c)
    assert set(v) == set(d.p.EFFECTS)
    assert [v[k] for k in ("dirX", "dirY", "lenX", "lenY", "diag", "interaction")] == [
        2,
        -7,
        4,
        -5,
        -3,
        9,
    ]
    assert (v["bank"], v["bypass"], v["through"]) == (-6, -2, -4)


def test_crossed_and_library_length_imbalance_invalidates_comparison():
    g = np.tile(np.eye(5), (3, 10, 1, 1))
    g[1, 1] *= 1.15
    g[0, 9] *= 0.7
    geo = d.geometry(
        [{"gram": u.tolist(), "actual": np.ones((10, 3)).tolist()} for u in g]
    )
    assert all(geo["xx"][h]["matched"] and geo["yy"][h]["matched"] for h in d.GROUPS)
    assert not geo["xy"]["rot"]["matched"] and not geo["libB"]["peer"]["matched"]
    assert set(d.needs("through")) == {"libD", "libB"}
