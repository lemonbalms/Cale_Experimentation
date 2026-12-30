import numpy as np

from experiments.cale import pivot_caper_report as d


def test_paths_and_conditional_contrasts_use_their_own_backgrounds():
    c = {k: 0 for k in d.p.ARMS}
    c.update(
        {"111": 9, "011": 4, "101": 6, "110": 1},
        ownD=-2,
        ownB=1,
        gateD=3,
        upB=2,
        bothD=7,
    )
    v = d.effects(c, 5)
    assert set(v) == set(d.p.EFFECTS)
    assert [v[k] for k in ("111", "needA", "needM", "needT")] == [4, 5, 3, 8]
    assert [v[k] for k in ("own", "gateOnly", "upOnly", "extraGate", "extraUp")] == [
        -3,
        6,
        1,
        9,
        4,
    ]
    assert d.needs("needA") == {"111", "011"}
    assert d.needs("extraUp") == {"hostD", "hostB", "peerD", "peerB"}
    assert d.needs("gainOnly") == {"hostD", "hostB"}


def test_negative_projection_and_synergy_shares():
    x = np.array(
        [[[2 * a - b + 5 * a * t]] for a, b, t in (map(int, k) for k in d.p.WRITES)]
    )
    assert np.allclose(list(d.shares(x).values()), np.array([4.5, -1, 2.5]) / 6)


def test_rounded_products_use_nearest_even():
    x = np.array([1 + 1 / 256, 1 + 3 / 256, -1 - 3 / 256])
    assert d.product(x, 1).tolist() == [1, 1 + 1 / 64, -1 - 1 / 64]


def test_imbalance_or_zero_dose_prevents_claim():
    g = np.tile(np.eye(5), (3, 2, 1, 1))
    g[1, 1] *= 1.15
    geo = d.geometry(
        [{"gram": u.tolist(), "actual": np.ones((2, 3)).tolist()} for u in g],
        ["hostD", "hostB"],
    )
    assert geo["hostD"]["rot"]["matched"] and not geo["hostB"]["peer"]["matched"]
    g[0, 0] *= 0
    geo = d.geometry(
        [{"gram": u.tolist(), "actual": np.zeros((2, 3)).tolist()} for u in g],
        ["hostD", "hostB"],
    )
    assert not geo["hostD"]["rot"]["matched"]


def test_strong_switch_needs_direct_difference_and_both_controls():
    values = {f"BD_{fam}_{k}.B": 0 for fam in d.GROUPS for k in d.p.EFFECTS}
    for fam in d.GROUPS:
        for k, v in (("own", -1), ("up", 1), ("upOnly", 1)):
            values[f"BD_{fam}_{k}.B"] = v
    assert d.decide(values, "BD")["switch"]["up"]
    values["BD_peer_upOnly.B"] = 0
    assert not d.decide(values, "BD")["switch"]["up"]
