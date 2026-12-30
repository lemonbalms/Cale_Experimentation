import numpy as np

from experiments.cale import pivot_sumac_report as r


def test_interleaving_keeps_both_endpoints_with_the_same_stem():
    expected = np.arange(96 * 2 * 9).reshape(96, 2, 9)
    workers = [expected[j::3].reshape(64, 9).tolist() for j in range(3)]
    np.testing.assert_array_equal(r.interleave(workers), expected)


def test_margin_follows_prompt_without_reversing_gap():
    z = np.array(
        [
            [2, 5, 7, 8, 9, 42, 35, 9, 8],
            [0, 9, 2, 4, 4, 33, 35, 9, 4],
            [0, 6, 0, 6, 6, 33, 35, 6, 6],
        ]
    )
    assert r.metrics(z, [42, 35, 33]).tolist() == [
        [5, 8, 3, 1, 1],
        [9, 4, -5, 0, -5],
        [6, 6, 0, 0, 0],
    ]


def test_factorial_direction_and_adjusted_loss():
    x = {k: 0 for k in r.p.INTERVENE}
    x.update(a=4, b=5, ab=10, ga=6, ua=1, holda=6)
    x.update({k: (2, 5) for k in r.p.ALTER})
    d = r.effects(12, -2, 1, x)
    assert d["aAfter"] == 5 and d["bAfter"] == 6 and d["interact"] == 2
    assert d["aMinusB"] == -1 and d["prefa"] == 5 and d["holda"] == 6
    assert d["gateAftera"] == 3 and d["upAftera"] == -2 and d["producta"] == -2
    assert (
        d["live"] == 14
        and d["value"] == 11
        and d["native_offa"] == 7
        and d["offa"] == 8
        and d["offInteraction"] == -8
    )
