import json

import pytest

from experiments.cale import pivot_lexeme as p


def test_donor_differs_by_one_instruction_token_on_fresh_stems():
    assert json.loads((p.ROOT / "pivot-lexeme-inputs.json").read_text()) == p.spec()
    both = p.pairs() + p.prev.pairs()
    assert len({frozenset(x[:-1]) for x, y in both}) == 384
    assert len({frozenset(x) for pair in both for x in pair}) == 768
    for k in range(3):
        layout = p.prev.layout(k, p.pairs())
        for i, (words, frame) in enumerate(layout):
            for token, j in (("verb", 0), ("reply", 1)):
                q = p.partner(i, token)
                assert p.partner(q, token) == i and words == layout[q][0]
                assert [
                    idx
                    for idx, (x, y) in enumerate(zip(frame, layout[q][1], strict=True))
                    if x != y
                ] == [j]


def test_exchange_just_one_component_and_maintain_both_control_lengths():
    t = pytest.importorskip("torch")
    from experiments.cale.pivot_lexeme_gpu import variants

    w = t.zeros(4, 8192, dtype=t.bfloat16)
    w[1, 2048] = 1
    a = t.zeros(3, 8192, dtype=t.bfloat16)
    b = t.zeros_like(a)
    b[:, 0] = 8
    b[0, 2048:2050] = t.tensor([3, 4])
    b[1, 2049] = 2
    y, info = variants(a, b, w, 1)
    assert info[:, 0].tolist() == [0.75, 0, 0]
    assert info[0, 1:].tolist() == [5, 3, 3, 3, 3, 0, 0]
    assert (y["block"] + y["rest"]).equal(b)
    assert (y["axis"] + y["residual"]).equal(y["block"])
    assert y["undo"].equal(a) and y["plus"].equal(-y["minus"])
    assert y["axis"][1:].equal(a[1:])


def test_reuse_requires_identical_prefix_and_routes(monkeypatch):
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_lexeme_gpu as g

    class Toy(t.nn.Module):
        ex = 0

        def forward(self, x, i, w):
            return 2 * x

    monkeypatch.setattr(g.tally, "fixed", lambda e, x, i, w: 2 * x)
    grid = g.ReusePrefix(Toy())
    x = t.ones(4096, 2)
    idx = t.zeros(4096, 8)
    grid(x, idx, idx)
    x[63] = 6
    assert grid(x, idx, idx).equal(2 * x)
    idx[64, 7] = 1
    with pytest.raises(ValueError, match="routes"):
        grid(x, idx, idx)
