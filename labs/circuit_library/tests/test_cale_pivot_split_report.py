import numpy as np
import pytest

from experiments.cale import pivot_split_report as r


def fixture(name):
    s = r.p.Study(name)
    return s, {k: np.zeros((96, 17, 2, 2)) for k in ("pair", "own_gap", "donor", "own")}


def test_split_uses_change_in_change_not_ablated_score_or_control_loss():
    s, x = fixture("split")
    for k, v in {
        "open": 7,
        "rest": 3,
        "off.open": 20,
        "off.rest": 19,
        "other.open": 11,
        "other.rest": 7,
        "h18.open": 3,
        "h19.open": 1,
    }.items():
        x["pair"][:, s.I[k], 0, 1] = v
    t = r.terms(s, x)
    assert len(t) == 68
    for k, v in {
        "full": 4,
        "loss": 3,
        "contrast": 3,
        "half": 2,
        "h18": 1,
        "h19": 3,
        "subadditive": 1,
        "19larger": 2,
    }.items():
        assert np.all(t[k + ".0.margin"][0] == v)
        assert not t[k + ".1.margin"][0].any()
        assert not t[k + ".0.wins"][0].any()
    x["pair"][:, s.I["other.open"], 0, 1] = 7
    assert np.all(r.terms(s, x)["contrast.0.margin"][0] == -1)


def test_control_failures_block_only_relevant_exchange_verdict():
    s, x = fixture("exchange")
    for k, v in {
        "full": 6,
        "clean": 1,
        "complement": 3,
        "pair": 5,
        "other": 4,
        "reverse": 6,
        "turn": 2,
    }.items():
        x["pair"][:, s.I[k], 1, 1] = v
    t = r.terms(s, x)
    assert len(t) == 116
    for k, v in {
        "keep": 4,
        "remove": 3,
        "remove.half": 1,
        "keep.other": 1,
        "remove.reverse": -2,
        "keep.cue": 4,
    }.items():
        assert np.all(t[k + ".1.margin"][0] == v)
    gate = {"native": [{"pass": True}]}
    geom = {"bad": [0, 0], "missing": [0, 0], "controls": {"final_bad": [0, 0]}}
    results = {k: {"pass": True} for k in t}

    def score():
        return r.verdict(s, gate, geom, results)

    assert score()["primary.margin"]
    results["remove.reverse.1.margin"]["pass"] = False
    assert (
        not score()["primary.margin"]
        and score()["majority.margin"]
        and score()["primary.wins"]
    )
    geom["controls"]["final_bad"][1] = 1
    assert not score()["primary.wins"] and score()["native1.wins"]
    results["native1.natural.0.wins"]["pass"] = False
    assert not score()["native1.wins"] and score()["native0.wins"]
    gate["native"][0]["pass"] = False
    assert not any(score().values())


def test_mismatched_native_batch_rejected_even_when_clean_matches():
    def fake(n):
        return {
            "scores": {k: [0] * 68 for k in r.base.KEYS},
            "endpoints": ["a"] * 3,
            "reads": [[l, [0] + [1] * (14 - n) + [0] * n + [0]] for l in (32, 33)],
            "discarded": [[1] * n, [1] * n],
        }

    a, b = fake(2), fake(14)
    assert not any(r.compare([a], [b]).values())
    b["endpoints"][2] = "b"
    b["discarded"][0][0] = 0
    assert r.compare([a], [b])["endpoints"] == r.compare([a], [b])["upstream"] == [0]
    b["scores"]["letters"][-1] = 1
    with pytest.raises(ValueError, match="separate batch"):
        r.compare([a], [b])


def test_reduction_replay_never_replaces_the_original_measurement():
    base = np.ones((16, 2, 2), dtype=np.float32)
    layout = np.ones((2, 2, 2, 2), dtype=np.float32)
    adjacent = np.nextafter(np.float32(1), np.float32(2))
    base[7, 0, 0] = adjacent
    original = {"damage": base.tolist(), "controls": [[], layout.tolist()], "score": 1}
    again = original | {"layout": layout.tolist()}
    _, audit = r.compare_reduction([original], [again])
    assert not audit["original_bitwise"] and audit["same_shape_exact"]
    assert audit["original_norm_differences"] == [0, 1]
    with pytest.raises(ValueError, match="changed repeated"):
        r.compare_reduction([original], [again | {"score": 0}])
    with pytest.raises(ValueError, match="same-shape"):
        r.compare_reduction([original], [again | {"layout": (layout * 2).tolist()}])
    original["damage"][7][0][0] = float(np.nextafter(adjacent, np.float32(2)))
    with pytest.raises(ValueError, match="one float32"):
        r.compare_reduction([original], [again])
