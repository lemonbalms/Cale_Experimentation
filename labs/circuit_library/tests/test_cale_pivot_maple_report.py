"""Known factorial effects, margin gates, geometry and end-to-end null tests."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_maple_report as r

p = r.p


def state(n=None):
    shape = (96, 2) if not n else (96, 2, n)
    return {
        "gap": np.ones(shape),
        "lead": np.ones(shape),
        "C": np.ones(shape, bool),
        "T": np.zeros(shape, bool),
    }


def fake():
    return {
        "native": {"correct": state()["C"]},
        "eligibility": {"eligible": True},
        "rotations": {
            k: {str(n): {"valid": True} for n in p.SCALES} for k in p.CONTEXTS
        },
        "controls": {k: {"valid": True} for k in p.LEVELS},
        "arms": {
            k: {name: state() for name in p.arms(k)} for k in (p.NATIVE, *p.SOURCES)
        },
        "values": {k: np.ones((96, 2)) for k in p.CONTEXTS},
        "split": {k: {name: state(16) for name in p.REFERENCES} for k in p.LEVELS},
        "messages": {k: state(32) for k in p.LEVELS},
        "margins": {
            k: {
                t: {
                    path: {
                        "geometry": {"matched": True},
                        **{m: state(2) for m in r.d.KINDS},
                    }
                    for path in r.d.PATHS
                }
                for t in r.d.TARGETS
            }
            for k in p.LEVELS
        },
    }


def test_no_signal_means_no_signed_contribution(monkeypatch):
    f = fake()
    monkeypatch.setattr(r.d, "load", lambda root: ([], {}))
    monkeypatch.setattr(r.d, "align", lambda jobs, i: f)
    rec = r.main()
    assert rec["count"] == 6768
    assert '"pass": true' not in json.dumps(rec, allow_nan=False)
    for z in rec["frames"].values():
        assert all(not any(v["verdict"].values()) for v in z["fixed"].values())


def test_split_order_gives_each_partner_half_the_interaction():
    x = np.arange(32)
    y = (2 * (x & 1) - 3 * ((x >> 1) & 1) + 10 * ((x & 5) == 5))[None, :].astype(float)
    result = r.allocation(y, p.MESSAGES)
    assert [v.item() / 120 for v in result.values()] == [7, -3, 5, 0, 0]
    with pytest.raises(ValueError, match="orders"):
        r.allocation(y[:, :16], p.MESSAGES)


def test_dose_is_excluded_if_perpendicular_shift_or_first_cue_is_not_controlled():
    x, y = fake(), fake()
    k = "core"
    a = x["arms"][k]
    a["real.3.neg"]["gap"][:, 1] = 5
    assert r.fixed([x, y], k)["verdict"]["three"]
    a["orth.3.pos"]["gap"][:, 1] = 6
    assert not r.fixed([x, y], k)["verdict"]["three"]
    a["orth.3.pos"]["gap"][:, 1] = 1
    y["arms"][k]["invert"]["C"][:5, 1] = False
    assert not r.fixed([x, y], k)["valid"]
    y["arms"][k]["invert"]["C"][0, 1] = True
    assert r.fixed([x, y], k)["valid"]
    y["rotations"][k]["3"]["valid"] = False
    assert not r.fixed([x, y], k)["valid"]


def test_matching_and_strict_loss_require_the_same_prompt():
    a, b = [state(), state()], [state(), state()]
    selected = np.arange(96) < 90
    a[0]["gap"][:, 1] = 1.25
    b[0]["gap"][:, 1] = 1.5
    b[0]["gap"][:9, 1] = 1.625
    b[1]["T"][6:11, 1] = True
    b[0]["C"][6, 1] = False
    z, _, lost = r.margin_set(a, b, selected, 1.5)
    assert z["all"]["lost"] == [0, 4] and lost.sum() == 4
    assert z["enough"] and z["supported"]["lost"] == [0, 2]
    b[0]["gap"][9, 1] = 1.625
    assert not r.margin_set(a, b, selected, 1.5)[0]["enough"]


def test_column_rotation_and_rounded_lengths():
    g = np.tile(np.eye(2), (96, 2, 1, 1))
    assert r.d.distance(g)["valid"]
    g[..., 0, 1] = 0.1
    assert not r.d.distance(g)["valid"]
    with pytest.raises(ValueError, match="Gram"):
        r.d.gram(g[:64, 0], 2)
    with pytest.raises(ValueError, match="identity"):
        r.d.scores(np.zeros((64, 7)), ())
