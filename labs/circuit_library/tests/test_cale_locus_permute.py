"""Require ordered action on four labels even when the axes are oblique."""

import pytest


def test_noncommuting_relabelings_and_rank_failures():
    torch = pytest.importorskip("torch")
    from experiments.cale import locus_permute as m

    rng = torch.Generator().manual_seed(41)
    letters = torch.randn((4, 48), dtype=torch.double, generator=rng)
    delta = torch.stack(
        [letters[j] - letters[i] for i in range(4) for j in range(i + 1, 4)]
    ).repeat(16, 1)
    centers = m.prototypes(delta)
    assert torch.allclose(centers.T, letters - letters.mean(0))
    spaces = m.gpu.basis(delta, 31)
    maps = m.maps(centers, spaces[0])
    x, y = (1, 0, 2, 3), (0, 2, 1, 3)
    assert m.compose(x, y) == (1, 2, 0, 3) and m.compose(x, y) != m.compose(y, x)
    assert torch.allclose(maps[x] @ maps[y], maps[m.compose(x, y)])
    with pytest.raises(ValueError, match="fit span"):
        m.maps(centers * 0, spaces[0])
    w = torch.randn((16, 48), generator=rng).bfloat16()
    saved = w.clone()
    trial = m.audit(w, centers, spaces)
    assert trial["check"]["eligible"] and len(trial["rows"]) == 24
    assert all(len(row["composition"]) == 24 for row in trial["rows"].values())
    assert torch.equal(w, saved)
