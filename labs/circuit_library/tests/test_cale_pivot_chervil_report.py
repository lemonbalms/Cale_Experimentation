import numpy as np

from experiments.cale import pivot_chervil_report as d


def test_sign_change_is_not_sufficient_for_required_channel_claim():
    v = {f"BD_{t}_{k}.B": 0 for k in d.p.EFFECTS for t in d.GROUPS}
    for t in d.GROUPS:
        for k, h in [
            ("HH", -1),
            ("OO", 1),
            ("transfer", 1),
            ("afterA", 1),
            ("afterB", 1),
            ("OH", -1),
            ("HO", 1),
            ("replaceB", 1),
        ]:
            v[f"BD_{t}_{k}.B"] = h
    answer = d.decide(v, "BD")
    assert answer["switch"] and answer["B_alone"] and answer["B_required"]
    assert not answer["A_required"]
    v["BD_peer_afterA.B"] = 0
    assert not d.decide(v, "BD")["B_required"]


def test_contrasts_compare_same_signal_against_neutral_and_preserve_channel_order():
    x = {k: 0 for k in d.p.ARMS}
    x.update(HHD=-4, HHB=2, OOD=3, OHD=1, HOD=5, ZOD=-2)
    v = d.effects(x)
    assert set(v) == set(d.p.EFFECTS)
    assert (v["transfer"], v["afterA"], v["afterB"], v["offO_A"]) == (9, 2, -2, 5)
    assert d.needs("cutA_H") == {"hostD", "hostB"}
    assert d.needs("afterB") == {"hostD", "hostB", "peerD", "peerB"}


def test_sign_ties_and_minimum_slice_rule():
    pred = -np.ones((96, 4))
    pred[:9, 0] = 0
    q = d.readout(pred, -np.ones((96, 2)), np.ones(96), np.full(96, 33))
    assert [q["reader"][k] for k in ("product", "label", "logit", "zero")] == [
        87,
        87,
        87,
        9,
    ]
    assert q["constant"]["label"] == q["pair223"]["label"] == 0
    frames = {"x": {"a": {"reader": q}}}
    assert all(d.qualify(frames).values())
    q["reader"]["logit"] = 86
    assert not d.qualify(frames)["logit"]
