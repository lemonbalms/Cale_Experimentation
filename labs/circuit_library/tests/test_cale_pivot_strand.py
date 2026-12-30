import pytest

from experiments.cale import pivot_strand as p


def test_masks_and_calibration_are_prespecified():
    assert len(set(p.ARMS)) == len(p.ARMS) == 34
    assert p.FRAMES.count(("copy", "Reply", "last")) == 1
    assert len(p.PROBES) == 4
    assert p.pairs() != p.prev.pairs() and len(p.pairs()) == 288


def test_streams_are_contiguous_and_reverse_independently():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_strand_gpu as g

    x = torch.arange(4 * 8192, dtype=torch.float64).reshape(4, -1)
    for mask in range(16):
        y = g.mix(x, mask)
        for j in range(4):
            sl = slice(j * 2048, (j + 1) * 2048)
            assert y[:, sl].equal((x[[1, 0, 3, 2]] if mask & (1 << j) else x)[:, sl])
        assert g.mix(y, mask).equal(x)


def test_turns_are_local_and_calibration_follows_token_identity():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_strand_gpu as g

    x = torch.randn(4, 8192)
    i = p.FRAMES.index(("copy", "Reply", "last"))
    edits, rec = g.edits(x, torch.tensor([35, 33, 33, 35]), i)
    assert tuple(edits) == p.ARMS
    expected = (x[[1, 2]].double() - x[[0, 3]].double()).sum(0)
    assert torch.tensor(rec["calibration"], dtype=torch.float64).equal(expected)
    assert edits["1.plus"][:, 2048:].equal(x[:, 2048:])
    assert edits["back1.minus"][:, 2048:].equal(g.peer(x)[:, 2048:])
    assert edits["15"].equal(g.peer(x))
