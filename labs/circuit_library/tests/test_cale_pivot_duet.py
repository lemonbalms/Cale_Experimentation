import json

import pytest

from experiments.cale import pivot_duet as d


def test_unseen_pairs_and_equal_frame_coverage():
    assert d.spec() == json.loads((d.ROOT / "pivot-duet-inputs.json").read_text())
    seen, used = d.history()
    for a, b in d.pairs():
        assert a[:4] == b[:4] and set(a[-1] + b[-1]) == set("JK")
        assert len(set(a)) == len(set(b)) == 5 and frozenset(a[:4]) not in seen
        seen.add(frozenset(a[:4]))
        for w in (a, b):
            assert frozenset(w) not in used
            used.add(frozenset(w))
    for i, panel in enumerate("AB"):
        for frame in d.FRAMES:
            expected = {w for pair in d.pairs()[96 * i : 96 * (i + 1)] for w in pair}
            actual = [
                w
                for j in range(3)
                for b in d.layout(j)
                if b["panel"] == panel and b["frame"] == frame
                for w in b["words"]
            ]
            assert len(actual) == 192 and set(actual) == expected


def test_single_channel_gate_and_up_exchange_has_no_other_effect():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_duet_gpu as g

    x = t.arange(1, 17, dtype=t.float).view(4, 4)
    y = x + 3
    for op in ("gate", "up", "both"):
        got = g.mix({"gate": x, "up": y}, 1, op)
        for i in range(4):
            for j in range(4):
                a = i ^ 1 if j == 1 and op != "up" else i
                b = i ^ 1 if j == 1 and op != "gate" else i
                assert got[i, j] == x[a, j] * y[b, j]
    with pytest.raises(ValueError):
        g.mix({"gate": x, "up": y}, 1, "bad")
