from experiments.cale import lab_plan
from experiments.cale import pivot_order as p


def test_independent_diagnostic_lists_have_opposite_order_predictions():
    old = {frozenset(w) for z in p.PAST for w in z}
    assert len(old) == 5592 and len(p.panels()) == 2
    for group in p.panels():
        assert len(group) == 96
        for i, w in enumerate(group):
            key = frozenset(w)
            assert len(key) == 4 and key.isdisjoint("AXZ") and key not in old
            old.add(key)
            assert w[0] != min(w) and w[-1] != max(w)
            assert (w[0] == max(w), w[-1] == min(w)) == [
                (False, False),
                (True, False),
                (False, True),
                (True, True),
            ][i // 24]


def test_schedule_and_pair_formats_are_fixed():
    assert (
        lab_plan.digest(p.PLAN)
        == "61229d80558da7a69efe1906f37b4becef47001205aaa129052ee0edd73c3cfb"
    )
    assert p.FAMILY == 256
    meta = p.frozen()["meta"]
    assert list(meta) == list(p.CONDITIONS)
    for label in ("a", "x", "z"):
        assert meta[label]["length"] == 66 and meta[label]["cue"] == -8
    for j in range(3):
        assert p.metadata(j)["words"] == [group[j::3] for group in p.panels()]
