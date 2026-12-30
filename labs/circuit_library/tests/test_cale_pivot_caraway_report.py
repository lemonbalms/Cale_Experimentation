import numpy as np

from experiments.cale import pivot_caraway_report as r


def test_interleave_restores_adjacent_third_and_fourth_subjects():
    x = np.arange(2 * 3 * 64).reshape(2, 3, 64)
    v = r.interleave(x)
    assert v.shape == (96, 4, 1)
    for i, row in enumerate(v):
        assert np.array_equal(
            row[:, 0], x[i % 2, i // 2 % 3, 4 * (i // 6) + np.arange(4)]
        )


def test_head_precision_and_channel_clamp_are_separate():
    x = np.array(
        [[-1, 0, 1, -1, 1, 0, 0], [1, 1, -1, 0, 1, 0, 0], [-1, 1, 1, 1, 1, 0, 0]]
    )
    d = r.summary([(x, 42, 0, 0)])
    assert d["tie"]["correct"] == [0, 1, 0, 1, 0, 0]
    assert d["opposite"]["wrong"] == [1, 0, 0, 1, 0, 0]
    assert d["all"]["n"] == 3 and d["dots"] == 42


def test_binary_model_disagreement_excludes_ties_and_counts_each_side():
    y = np.array([33, 38] * 48)
    base = np.zeros((96, 9))
    base[:, 5] = np.where(y == 33, 38, 33)
    base[:, 7] = 2
    base[0, 7] = 0
    guess = np.where(y == 33, -1, 1)
    x = r.classify(
        np.zeros((96, 2)),
        guess,
        guess,
        -guess,
        y,
        base,
        {"rows": [{"sign": -1, "threshold": 0}] * 2},
        True,
    )
    assert x["incorrectClass"] == x["followTask"] == 95 and not x["followTop"]
    assert x["hits"]["present"] == [48, 0] and x["hits"]["gate"] == [0, 0]
    assert x["hits"]["reader"] == [48, 48]
    x["hits"]["reader"] = [48, 43]
    assert not r.qualify({"a": {"b": {"reader": x}}})["reader"]


def test_bf16_dot_check_catches_rounding_at_half_steps():
    assert r.bf(np.array([1 + 1 / 256, 1 + 3 / 256, -1 - 3 / 256])).tolist() == [
        1,
        1 + 1 / 64,
        -1 - 1 / 64,
    ]


def test_replicated_polarity_needs_paired_ablation():
    v = {
        f"M_{family}_{name}.B{suffix}": 1
        for family in r.GROUPS
        for name in ("HH", "ZH", "off140")
        for suffix in ("", "64")
    }
    v["M_peer_off140.B"] = 0
    assert r.decide(v, "M", 1) == {"B": False, "B64": True}
