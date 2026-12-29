"""Check crossing order, polarity, gain/loss accounting and pairing."""

import numpy as np
import pytest

from experiments.cale import trio_context as m


def test_each_context_changes_only_one_read_and_keeps_the_pair():
    for mode, b in m.BASE.items():
        for q in m.PAIRS:
            name = mode + "." + q + "."
            path = m.PATHS[name + "base"]
            assert path[2] + path[6] == q
            assert m.code(mode, q) == "".join("0" if c == b else "b" for c in q)
            for i in m.OTHERS:
                alt = m.PATHS[name + str(i)]
                assert [j + 25 for j in range(15) if alt[j] != path[j]] == [i]
                assert path[i - 25] == b
    src = {k: [1, 0, 0, 0] for k in m.p.ARMS}
    z = {k: [1, 0, 0, 0] for k in m.KEYS}
    m.replay(z, src)
    for k in ("pass.11.25", "cut.00.30", "cut.read.00b", "cut.read.bbv", "undo.l"):
        with pytest.raises(ValueError):
            m.replay(z | {k: [1, 0, 0, 1]}, src)


def test_averages_preserve_lists_and_high_minus_low_sign():
    old = [2, 1, 0, 0]
    new = [1, 2, 0, 0]
    z = {k: old for k in m.KEYS}
    for mode in m.BASE:
        for q in m.PAIRS:
            for i in ("base", "25", "30", "35", "39"):
                z[mode + "." + q + "." + i] = (
                    new if (mode == "pass") == (i == "35") else old
                )
            for t in "0kvb":
                z[mode + ".read." + m.code(mode, q) + t] = (
                    new if (mode == "pass") == (t in "bv") else old
                )
    result = m.estimate([z] * 96, np.ones(96, dtype=int))
    for mode in m.BASE:
        v = result[mode]
        assert v["average"]["35"]["net"] == 96
        assert v["difference"]["25"]["positive"] == 96
        assert v["pairs"]["11"]["projection"]["v"]["margin"] == 2
        assert v["pairs"]["01"]["projection"]["k_after_v"]["net"] == 0
