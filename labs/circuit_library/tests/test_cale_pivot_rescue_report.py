import numpy as np
import pytest

from experiments.cale import pivot_rescue_report as r


def test_all_native_misses_retained_without_counting_permutations_twice():
    summary = r.screen.main()
    assert summary == r.p.references()
    for k, errors in zip("AB", (34, 28), strict=True):
        report = summary["cohorts"][k]
        assert (
            errors
            == report["screen"]["strict_errors"]
            == report["error_stems"]
            == report["selected"]["strict_errors"]
        )
        assert len({frozenset(c["word"][:4]) for c in report["cases"]}) == 96


def test_exact_sign_counts_discordant_stems_once():
    x = np.ones(15, bool)
    y = np.zeros(15, bool)
    assert r.signs(x, y) == {"for": 15, "against": 0, "p": 1 / 32768, "pass": True}
    assert not r.signs(x[:14], y[:14])["pass"]
    assert r.signs(y, x)["p"] == r.signs(y, y)["p"] == 1


def test_stability_rejects_ties_and_a_different_wrong_winner():
    row = {"tie": False, "top": [36, 32]}
    ids = np.full((1, 17, 4, 2), 36)
    flags = np.ones((1, 17, 4), bool)
    x = [{"ids": ids.copy(), "strict": flags.copy()} for _ in range(3)]
    assert r.state(row, x, 0) == "error"
    x[2]["ids"][0, 0, 0, 0] = 35
    assert r.state(row, x, 0) == "unstable"
    x[2]["ids"][0, 0, 0, 0] = 36
    x[1]["strict"][0, 16, 0] = False
    assert r.state(row, x, 0) == "unstable"
    assert r.state({**row, "tie": True}, x, 0) == "unstable"


def test_stem_contrasts_are_paired_by_group_and_do_not_pool_controls():
    x = {"margin": np.zeros((384, 17, 4)), "wins": np.zeros((384, 17, 4), int)}
    for i in range(4):
        x["margin"][i::4, 1, :] = 2 * (i + 1)
        x["margin"][i::4, 2, :] = 0.5 * (i + 1)
    t, means = r.terms(x)
    assert means["margin"]["edit"] == [1, 2, 3, 4]
    assert (t["average.edit.adjusted.margin"][0] == 1.875).all()
    assert (t["boundary.average.adjusted.margin"][0] == 1.5).all()
    assert (t["boundary.QRST.raw.margin"][0] == 2).all()
    assert (t["WXYZ.drop38.down.margin"][0] == -4).all()
    assert len(t) == 232


def test_dose_and_repair_checks_fail_closed():
    scores = {
        "values": [[3, 2]] * 64,
        "top": [[32, 33]] * 64,
        "letters": [[3, 2] + [1] * 24 for _ in range(64)],
    }
    z = {
        "dose": [[1, 0.3, 1.02] for _ in range(4)],
        "endpoints": [c * 64 for c in "abcba"],
        "shared": [[i, [[1] * 4] * 3] for i in r.p.LAYERS],
        "scores": scores,
    }
    r.validate(z)
    z["dose"][2][2] = 0.96
    with pytest.raises(ValueError, match="control size"):
        r.validate(z)
    z["dose"][2][2] = 1
    z["scores"]["letters"][56][2] = 1.25
    with pytest.raises(ValueError, match="repair"):
        r.validate(z)
