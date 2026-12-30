import numpy as np

from experiments.cale import pivot_quartet_report as r


def dummy():
    x = np.zeros((96, 17, 4))
    return {k: np.zeros((*x.shape, 4)) for k in ("scores", "wins")} | {
        k: x.copy() for k in ("all", "all_wins", "gap", "won")
    }


def test_fixed_letter_bias_and_offsets_cancel_under_rival_switches():
    x = dummy()
    y = x["scores"]
    y[:] = np.arange(4) * 9
    y += np.arange(17)[None, :, None, None]
    assert not r.identity(y, 1).any()
    for j in (1, 2, 3):
        y[:, j, :, j] += 2
        y[:, j + 3, :, j] -= 3
        y[:, j + 8, :, j] += 1
    y[:, 1:4, :, 0] += 1000
    terms, denom, slots = r.terms({"first": dummy(), "last": x})
    assert len(terms) == 84
    for k, value in {
        "included": 2,
        "excluded": 3,
        "adjusted": 1,
        "contrast": 5,
    }.items():
        key = f"last.{k}.margin"
        assert np.all(terms[key][0] == value) and denom[key] == 1
        assert slots[key] == [value] * 4 and denom[f"last.{k}.wins"] == 24
        assert np.all(terms[f"cue.{k}.margin"][0] == value)
        assert not terms[f"first.{k}.margin"][0].any()


def test_relative_gap_is_sum_of_external_reference_contrasts():
    x = dummy()
    j = r.I["center"]
    x["gap"][:, j] = -2
    x["scores"][:, j, :, 1:] = 5
    x["scores"][:, j, :, 0] = 1
    x["all"][:, j] = 22 * 3 + 16
    tests, _, _ = r.terms({"last": x, "first": dummy()})
    for name, value in {
        "center.lead": 2,
        "center.relative": 4,
        "center.relative.over": 4,
        "above_outside": 2,
        "outside_above_own": 2,
    }.items():
        assert np.all(tests[f"last.{name}.margin"][0] == value)
    passed = {k: {"pass": True} for k in tests}
    assert r.verdict(True, passed)["identity.margin"]
    passed["last.adjusted.margin"]["pass"] = False
    assert not r.verdict(True, passed)["identity.margin"]
    assert not r.verdict(True, passed)["cue.identity.margin"]
    assert r.verdict(True, passed)["penalty.margin"]
    assert not any(r.verdict(False, passed).values())


def test_quartet_decoding_orders_all_three_rivals_and_rejects_ties():
    words = [["ABCD", "ABCE", "ABCF", "ABCG"]]
    row = {"letters": [], "top": [], "values": []}
    for _ in r.ARMS:
        for i in range(4):
            vals = np.arange(26, dtype=float)
            vals[3 + i] = 30
            vals[0] = 30 if i == 0 else 29
            row["letters"].append(vals)
            row["top"].append([35 + i, 32])
            row["values"].append([30, vals[0]])
    actual = r.decode(words, [{"scores": row}], "last")
    assert actual["won"][0, 0].tolist() == [0, 1, 1, 1]
    assert actual["scores"][0, 0, 3].tolist() == [30, 3, 4, 5]
    assert actual["ties"][0, 0].tolist() == [True, False, False, False]
    first = r.decode(words, [{"scores": row}], "first")
    assert not first["won"].any()
    assert first["gap"][0, 0].tolist() == [0, -1, -1, -1]
