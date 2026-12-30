import pytest

from experiments.cale import pivot_tandem as p


def test_selected_joint_and_restoration_are_complementary():
    assert len(set(p.ARMS)) == len(p.ARMS) == 12
    assert int(p.PROBES["5"][1]) ^ 5 == 15
    assert p.pairs() == p.prev.pairs()


def test_accompanying_trial_leaves_original_scores_and_other_streams_untouched():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_tandem_gpu as g

    x = torch.randn(4, 8192)
    y = g.s.peer(x)
    z, t = g.append(x, {p.NATIVE: x, p.FULL: y}, {"turns": {"15": []}})
    assert set(t["joint"]) == set(p.CONTROLS)
    assert z["5"].equal(g.s.mix(z["1"], 4))
    assert z["10"].equal(g.s.mix(y, 5))
    assert z["5.plus"][:, 2048:4096].equal(x[:, 2048:4096])
    assert z["back5.minus"][:, 6144:].equal(y[:, 6144:])
