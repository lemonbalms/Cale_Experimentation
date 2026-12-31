import pytest

from experiments.cale import pivot_rooibos_report as r


def example():
    w = {}
    rows = [{"means": {key: [-1.0] for key in r.p.PAIRS}}]
    for z in "01":
        for key in r.p.PAIRS:
            for label in ("rotate", "peer"):
                for field in r.p.FIELDS:
                    w[f"{z}_{label}_{key}.{key}.{field}"] = -1
        for key in r.p.NEIGHBORS:
            for field in r.p.FIELDS:
                w[f"{z}_neighbor_{key}.{key}.{field}"] = -1
        for key in r.p.WEIGHT_TESTS:
            w[f"{z}_weight_{key}.{key}.gap"] = -1
        for key in r.p.MATCH:
            for field in r.p.FIELDS:
                w[f"{z}_length_{key}.{key}14.{field}"] = -1
    return w, rows


def test_weight_evidence_requires_both_contrasts_and_serial_effects():
    w, rows = example()
    assert r.decide(w, rows)["weights"] == list(r.p.WEIGHTS)
    w["0_weight_cutrouted.cutrouted.gap"] = 0
    w["1_peer_dropsharedOnly14.dropsharedOnly14.gap"] = 0
    d = r.decide(w, rows)
    assert (
        d["weights"] == ["attention", "h22"]
        and "routed" in d["serial"]
        and "shared" in d["sources"]
    )
    w["1_length_dNeed.dNeed14.gap"] = 0
    assert r.decide(w, rows)["weights"] == []
    del w["1_length_dNeed.dNeed14.gap"]
    with pytest.raises(ValueError, match="coverage"):
        r.decide(w, rows)


def test_reject_bad_weight_norms_and_projected_leakage():
    g = {"remove": [2, 0.01, 1.0], "plus": [2, 1, 0.01], "minus": [2, 1, -0.01]}
    assert r.valid(g)
    for name, value in (
        ("plus", [2.2, 1, 0]),
        ("minus", [2, 0.99, 0.1]),
        ("remove", [2, 0.11, 1]),
    ):
        assert not r.valid({**g, name: value})


def test_source_matching_checks_both_nonzero_endpoints():
    assert set(r.axes("dropinputOnly14")) == {"u31", "u30"}
    assert set(r.axes("putsharedNeed14")) == {"u8"}
    assert set(r.axes("dNeed14")) == {"d7", "d0"}
    assert all(set(r.axes(k)) <= set(r.SOURCES) for k in r.p.PAIRS)


def test_head_support_requires_both_neighbors_and_the_serial_parent():
    w, rows = example()
    w["1_neighbor_puth22.puth22.gap"] = 0
    assert "h22" not in r.decide(w, rows)["serial"]
    w["0_peer_dropcarryNeed14.dropcarryNeed14.gap"] = 0
    assert not r.decide(w, rows)["serial"]


def test_threshold_uses_larger_family_and_strict_quarter_gate():
    import numpy as np

    assert r.old.tail(24, 0) == 2 ** (-24)
    x = np.zeros((96, 2, 3))
    for quarter in np.split(x, 4):
        quarter[:6, :, 0] = 1
    assert 2 ** (-25) < 0.025 / r.p.FAMILY < 2 ** (-24)
    x[6, 0, 0] = 1
    assert r.directional(x, np.array([True, True]))["pass"] == [True, False]
    x[:24, :, :] = 0
    x[24:, :, :1] = 1
    assert not any(r.directional(x, np.array([True, True]))["pass"])
