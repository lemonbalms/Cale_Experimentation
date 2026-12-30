import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_mace_gpu as a


def test_all_factor_combinations_isolate_the_declared_operand():
    host = {"u": 2, "g": 3}
    live = {"u": 5, "g": 7}
    pairs = [a.operands(host, live, key) for key in a.p.VERTICES]
    assert [x[0] for x in pairs] == [host] * 4 + [live] * 4
    assert [x[1] for x in pairs] == [6, 14, 15, 35] * 2


def test_routes_compare_sets_and_edits_preserve_the_source_and_prefix():
    x = torch.arange(60).view(3, 4, 5)
    y = a.replace_last(x, torch.zeros((3, 5)))
    assert not y[:, -1].count_nonzero() and x[:, -1].count_nonzero() == 15
    assert x[:, :-1].equal(y[:, :-1])
    assert a.reroute(x[:, -1], x[:, -1].flip(1)) == [0, 0, 0]
    assert a.reroute(x[:, -1], y[:, -1]) == [1, 1, 1]
