"""Counts discard peer identities and inputs but preserve the target's full routing."""

import pytest

from experiments.cale import pivot_tally as t


def test_both_sides_cover_every_original_strict_error():
    s = t.prior.prior.references()
    trials = [x for j in range(3) for x in t.trials(s, j)]
    assert len(trials) == len({m["word"] for m, _ in trials}) == 62
    for m, (a, b) in trials:
        assert a[m["slot"]] == b[m["slot"]] == m["word"]
        assert a != b and len(a) == len(b) == 64
        assert s["cohorts"][m["cohort"]]["cases"][m["case"]]["lead"] < 0


def test_peer_histogram_and_zero_inputs_at_every_slot():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_tally_gpu as g

    gen = torch.Generator().manual_seed(374)
    idx = torch.randint(256, (4096, 8), generator=gen)
    other = torch.randint(250, (4096, 8), generator=gen)
    x = torch.randn((4096, 16), generator=gen)
    w = torch.randn((4096, 8), generator=gen)
    for i in range(64):
        sl = slice(64 * i, 64 * (i + 1))
        mask = torch.ones(len(idx), dtype=torch.bool)
        mask[sl] = False
        counts = g.peer_counts(other, sl)
        assert torch.equal(counts, torch.bincount(other[mask].flatten(), minlength=256))
        z, labels, weights = g.synthetic((x, idx, w), sl, counts)
        assert torch.equal(g.peer_counts(labels, sl), counts)
        assert not z[mask].any() and not weights[mask].any()
        assert (
            labels[sl].equal(idx[sl])
            and z[sl].equal(x[sl])
            and weights[sl].equal(w[sl])
        )
    with pytest.raises(ValueError):
        g.peer_counts(idx[:63], sl)
