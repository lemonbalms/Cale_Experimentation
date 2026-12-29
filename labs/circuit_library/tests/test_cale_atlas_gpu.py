"""CPU-only tensor checks. The anchor path must not read other pairs."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import atlas_calib as c
from experiments.cale import atlas_paths as edit
from experiments.cale import atlas_plan as p
from experiments.cale import atlas_replay


def test_replay_reconstructs_only_the_two_recipient_rows():
    for seed in p.SEEDS:
        pairs = p.generate(seed)
        assert atlas_replay.recipients(seed) == [
            v for i, v in enumerate(pairs) if i % 16 < 2
        ]


def test_anchor_edges_exclude_every_held_out_direction():
    x = {k: torch.full((1, 1, 512), float(j + 1)) for j, k in enumerate(c.PAIRS)}
    with pytest.raises(ValueError, match="anchor edges"):
        c.compose(x)
    star = c.compose({k: x[k] for k in c.PAIRS[:3]})
    assert torch.equal(star["BC"], x["AB"]) and torch.equal(star["BD"], x["AC"])
    assert torch.equal(star["CD"], star["BD"] - star["BC"])


def test_frozen_controls_are_independent_of_every_donor_activation():
    gen = torch.Generator().manual_seed(7171)

    def draw():
        return torch.randn(1, 94, 512, generator=gen, dtype=torch.bfloat16)

    vectors = {k: draw()[:, edit.U].float() for k in c.PAIRS}
    star = c.compose({k: vectors[k] for k in c.PAIRS[:3]})
    for pair in p.PAIRS:
        original = {str(k): draw() for k in p.ROWS}
        for a, b, n in p.PREFIXES:
            original[str(b)][:, :n] = original[str(a)][:, :n]
        alt = {k: (draw() if int(k) >= 8 else v) for k, v in original.items()}
        for a, b, n in p.PREFIXES:
            if a >= 8:
                alt[str(b)][:, :n] = alt[str(a)][:, :n]
        runs = []
        for s in (original, alt):
            logs = {}
            edit.expand(s, 23, logs, pair=pair, direct=vectors, star=star)
            replay = atlas_replay.edits(s["0"], s["1"], pair, vectors, star)
            for method in p.methods(pair):
                assert torch.equal(replay[method + ".add"], s[method + ".add"])
                assert torch.equal(
                    replay[method + ".alone"][:, edit.L], s["0"][:, edit.L]
                )
            edit.expand(s, 24, logs, pair=pair, direct=vectors, star=star)
            for method in p.methods(pair):
                assert torch.equal(s[method + ".u.rescue"], s[method + ".add"])
                assert torch.equal(s[method + ".u.revert"], s["l"])
            runs.append(s)
        for k in p.keys(pair) - {"8", "9", "12", "13", "paired"}:
            assert torch.equal(runs[0][k], runs[1][k])
        assert not torch.equal(original["paired"], alt["paired"])
