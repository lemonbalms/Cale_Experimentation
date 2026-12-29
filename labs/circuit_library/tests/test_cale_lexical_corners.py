import numpy as np
import pytest

from experiments.cale import lexical_corners as x


def synthetic():
    # Canonical winners A A A B on either background. Controls choose B.
    states = np.zeros((96, 4, 2, 4))
    states[:, :, 0, 0] = 4
    states[:, :, 1, 1] = 5
    data = {
        "base": states,
        "ngram": states.copy(),
        "token": states[:, :, ::-1].copy(),
        "joint": states[:, :, ::-1].copy(),
    }
    for arm in ["keep", "block"]:
        data[arm] = np.zeros_like(states)
        data[arm][..., 0] = 3 if arm == "block" else 2
    for ctrl in x.CONTROLS:
        data[ctrl] = np.zeros_like(states)
        data[ctrl][..., 1] = 1
    return data


def test_mixed_states_reverse_order_for_ba():
    d = synthetic()
    ab = x.square(d, "AB")
    ba = x.square(d, "BA")
    assert np.array_equal(ab, ba[:, :, [0, 2, 1, 3]])
    assert x.square(d, "BA", "keep.n1")[0, 0, 2, 1] == 1
    assert x.square(d, "AB", "keep.n1")[0, 0, 1, 1] == 1
    with pytest.raises(ValueError):
        x.square(d, "AB", "token.n0")


def test_logit_drift_without_winner_change_blocks_joint_interpretation():
    d = synthetic()
    obs = {k: x.square(d, "AB") for k in ("live", "fixed")}
    first = x.analyze(d, obs, 0)
    assert first["same"] == first["overlap"] == 384
    assert all(x.decide([first, first], True).values())
    assert not x.decide([first, first], False)["overlap"]
    d["ngram"][0, 0, 1, 3] = 0.01
    second = x.analyze(d, obs, 0)
    assert second["drift"]["token"]["winner_changes"] == 0
    assert not any(x.decide([first, second], True).values())


def test_same_pair_is_required_even_when_marginal_rates_match(monkeypatch):
    d = synthetic()
    obs = {k: x.square(d, "AB") for k in ("live", "fixed")}
    for idx in range(2):
        d["keep"][idx::4, 0, idx, 1] = 6
    monkeypatch.setattr(x.match_report, "lower", lambda a: a.mean(0))
    results = x.analyze(d, obs, 0)
    assert results["same"] == 336 and results["natural"] == 384
    assert (
        results["tests"]["pattern.AB"]["passed"]
        and results["tests"]["pattern.BA"]["passed"]
    )
    assert not results["tests"]["pattern.same"]["passed"]


def test_pair_alignment_does_not_pool_or_drop_slots():
    z = np.arange(96 * 4 * 8 * 4).reshape(96, 4, 8, 4)
    mask = np.tile(np.arange(16) % 4 == 0, (96, 1))
    data = x.pairs({"test": z}, mask)["test"]
    assert np.array_equal(data, z[:, :, :2])
    mask[0, 0] = False
    with pytest.raises(ValueError):
        x.pairs({"test": z}, mask)
