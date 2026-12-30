import pytest

from experiments.cale import pivot_parallax as p


def test_list_and_cue_crossing_preserves_the_middle_and_spare():
    pairs = p.pairs()
    assert len(pairs) == 288 and len({pair[0][1:5] for pair in pairs[:96]}) == 96
    used = set()
    for a, b, c in zip(pairs[:96], pairs[96:192], pairs[192:], strict=True):
        x, y = a
        assert (
            x[:-1] == y[:-1]
            and {x[-1], y[-1]} == set("BD")
            and not set(x[:-1]) & set("BD")
        )
        assert all(len(set(word)) == 6 for word in a + b + c)
        for j, word in enumerate(a):
            assert b[j] == word[-1] + word[1:5] + word[0]
            assert c[j] == word[-1] + word[1:5] + a[1 - j][-1]
        sets = {frozenset(word) for word in a + b + c}
        assert len(sets) == 3 and not sets & used
        used.update(sets)
    assert len(p.ARMS) == len(set(p.ARMS)) == 19


def test_counterfactual_cue_donor_and_letter_donor_are_separate():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_parallax_gpu as g

    d = torch.zeros(8192, dtype=torch.float64)
    d[0] = d[2048] = 1
    x = torch.zeros(2, 8192)
    x[0, 0] = 3
    x[1, 2048] = 1
    cue = x.clone()
    cue[:, 0] += 8
    cue[:, 2048] += 9
    arms, record = g.edits(x, cue, g.axis(d))
    assert tuple(arms) == p.ARMS and tuple(record["turns"]) == p.CONTROLS
    assert arms["core"][:, 0].tolist() == [0, 3] and arms["rest"][:, 0].tolist() == [
        3,
        0,
    ]
    assert arms["signal"][:, 0].equal(cue[:, 0]) and arms["signal"][:, 1:].equal(
        x[:, 1:]
    )
    assert arms["remainder"][:, 0].equal(x[:, 0]) and arms["remainder"][:, 1:].equal(
        cue[:, 1:]
    )
    assert record["coefficient"] == [3, 0]


def test_prefix_pack_never_reuses_first_letter_and_rejects_prefix_drift(monkeypatch):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_parallax_gpu as g

    class Grid(torch.nn.Module):
        ex = None

        def forward(self, x, i, w):
            return x + w + i.float()

    grid = Grid()
    monkeypatch.setattr(g.base.fold.tally, "fixed", lambda ex, *args: grid(*args))
    fold = g.PrefixFold(grid, audit=True)
    x = torch.arange(4096).float().view(64, 64)
    x[:, :40] = 0
    x = x.flatten()[:, None].repeat(1, 8)
    for v in (x, x.roll(17 * 64, 0)):
        assert fold(v, v.long(), v).equal(grid(v, v.long(), v))
    assert fold.reference == 128 and fold.fallback == 0
    x[4] = 4
    assert fold(x, x.long(), x).equal(grid(x, x.long(), x))
    assert fold.fallback == 1
