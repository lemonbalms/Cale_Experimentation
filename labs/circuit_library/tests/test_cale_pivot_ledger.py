import pytest

from experiments.cale import pivot_ledger as p


def test_rank_by_worst_case_then_chronology():
    table = {key: [1, 1, 1, 1] for key in p.WRITES}
    table[p.WRITES[0]] = [0, 4, 4, 4]
    assert p.best(table) == p.WRITES[1]
    assert (
        len(table) == 80 and p.WRITES[2] == "1.ple" and p.WRITES[-1] == "39.attention"
    )


def test_chronological_swap_includes_both_native_paths():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_ledger_gpu as g

    peer = t.arange(8) ^ 1
    start = t.zeros(8, 18, dtype=t.bfloat16)
    x = t.randn(80, 8, 18, dtype=t.bfloat16)
    out = g.replay(start, x, peer)
    for i in range(82):
        z = start.clone()
        for j, w in enumerate(x):
            z = z + (w[peer] if i in (j, 81) else w)
        assert out[i].equal(z)
