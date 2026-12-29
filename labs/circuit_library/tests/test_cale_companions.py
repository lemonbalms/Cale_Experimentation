import numpy as np
import pytest

from experiments.cale import companions_plan as c
from experiments.cale import companions_report as r


def test_layout_crosses_the_first_row_independently_and_reverses_a_fixed_multiset():
    rows = c.p.generate(next(iter(c.p.SEEDS)))
    for i in range(48):
        modes = c.layouts(rows, i)
        for x in range(4):
            for y in (0, 3):
                indices = modes[f"{x}{y}"]
                assert [rows[k]["mask"] for k in indices] == [x] + [y] * 7
                assert indices[:1] == modes[f"solo{x}"]
                assert indices[1:] == modes[f"0{y}"][1:]
                assert indices[0] == modes["mix"][x]
        assert modes["mix"] == modes["reverse"][::-1]


def synthetic():
    z = {}
    for k in c.MODES:
        a = [int(k[-1])] if k.startswith("solo") else [0] * 8
        if k in c.GRID or k in c.REPLAY:
            a[0] = int(k[0])
        if k in ("mix", "reverse"):
            a[:4] = list(range(4))
        winners = np.array([3 if x != 3 else 1 for x in a])
        if k == "reverse":
            winners = winners[::-1]
        z[k] = np.broadcast_to(np.eye(4)[winners], (96, len(winners), 4)).copy()
    return z


def test_score_changes_must_survive_both_backgrounds_and_solo():
    z = synthetic()
    good = r.analyze(z)
    assert all(good["verdict"].values())
    assert good["reverse"]["affected"] == 0
    z["solo3"] = z["solo0"].copy()
    assert not r.analyze(z)["verdict"]["loss"]
    z["03"] = z["33"].copy()
    report = r.analyze(z)
    assert report["peer"]["0"]["winner_change"] == 96
    assert not report["verdict"]["larger"]


def test_trace_requires_equal_inputs_and_finite_nonempty_first_difference():
    d = {"0": {"layer": 4, "changed": {"out": {"positions": [-3], "peak": 0.03125}}}}
    r.verify(d)
    assert r.summarize([d] * 96)["0"]["layers"] == {"4": 96}
    d["0"]["changed"]["in"] = d["0"]["changed"]["out"]
    with pytest.raises(ValueError):
        r.verify(d)
    del d["0"]["changed"]["in"]
    d["0"]["changed"]["out"]["positions"] = [-96]
    with pytest.raises(ValueError):
        r.verify(d)


def test_observed_peer_changes_are_distinct_from_batch_reversal_and_solo_errors():
    summary = r.preflight.read(c.p.ROOT / "companions-audit.json")
    assert summary["replicated"] == {
        "loss": True,
        "interaction": False,
        "larger": False,
    }
    for group, alone, changed in (
        ("214", [95, 88, 81, 42], 45),
        ("215", [93, 88, 81, 44], 29),
    ):
        observed = summary["studies"][group]
        assert [v[3] for v in observed["presentations"]["solo"]["counts"]] == alone
        assert observed["peer"]["3"]["winner_change"] == changed
        assert observed["reverse"]["n"] == 768 and observed["reverse"]["affected"] == 0
        for v in observed["divergence"].values():
            assert v["layers"] == {"0": 96} and v["patterns"] == {"expert_out,out": 96}
