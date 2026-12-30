import numpy as np

from experiments.cale import pivot_anise_report as r


def test_worker_mismatch_vetoes_rotation_and_spares_peer():
    g = np.tile(np.eye(5), (3, 8, 1, 1))
    g[0, 6, 1, 1] = 1.12
    g[2, 0, 2, 0] = g[2, 0, 0, 2] = 0.051
    g[2, 4, 4, 4] = 0.89
    z = r.geometry(
        [{"gram": x.tolist(), "rounding": np.ones((8, 2)).tolist()} for x in g]
    )
    assert not z["span"]["rot"]["matched"] and z["span"]["peer"]["matched"]
    assert not z["ga"]["rot"]["matched"]
    assert not z["a"]["peer"]["matched"] and z["a"]["rot"]["matched"]
    assert r.depends("cue") == ["span", "other"]
    assert r.depends("prefb") == ["gb", "ub"]


def test_only_candidate_pays_half_path_threshold():
    v = np.array([[6.0, -12]])
    c = {k: np.full((1, 5, 2), float(i)) for i, k in enumerate((*r.PARTS, "clamp"))}
    result = r.effects(c, v)
    assert np.array_equal(result["half"][:, 1:], result["span"][:, 1:])
    assert np.array_equal(result["half"][:, 0], [[3, 12]])
    assert (result["through"] == -2).all() and (result["cue"] == -1).all()
    assert (result["prefa"] == -1).all() and (result["prefb"] == -1).all()
    assert set(result) == set(r.PARTS + r.p.EXTRA)
