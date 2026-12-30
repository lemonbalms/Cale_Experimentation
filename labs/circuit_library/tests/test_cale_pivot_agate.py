import pytest

from experiments.cale import pivot_agate as p


def test_every_requested_role_matches_a_421_word():
    assert len(p.INDICES) == 16
    for i in p.INDICES:
        for j in range(3):
            signs = p.roles(i, j)
            assert sum(signs) == 32
            for k, w in enumerate(
                p.prev.pairs()[96 * (i // 8) + j : 96 * (i // 8 + 1) : 3]
            ):
                for a, word in enumerate(w):
                    assert word[-1 if i % 2 else 0] == (
                        "B" if signs[2 * k + a] else "D"
                    )
    with pytest.raises(ValueError):
        p.roles(0, 0)


def test_projection_matches_421_and_preserves_separate_letter_sums():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_agate_gpu as gpu

    torch.manual_seed(423)
    x = torch.randn(2, 8192, dtype=torch.bfloat16)
    u = gpu.g.axis(torch.randn(8192, dtype=torch.float64))
    arms, _ = gpu.core(x, u)
    old, _ = gpu.g.edits(x, x.flip(0), u)
    assert all(arms[k].equal(old[k]) for k in p.ARMS)
    z = torch.arange(64).to(torch.bfloat16)[:, None].expand(-1, 2048)
    left, right = gpu.sums(z, [True, False] * 32)
    assert set(left) == {992} and set(right) == {1024}
