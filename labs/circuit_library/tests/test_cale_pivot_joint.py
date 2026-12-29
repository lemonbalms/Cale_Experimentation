import pytest


def test_same_batch_cutoffs_preserve_clean_and_mirror_only_the_prefix():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_joint_gpu as run

    e = 10
    z = torch.arange(2 * 28 * 6, dtype=torch.float32).reshape(2, 28, 6).repeat(8, 1, 1)
    h = run.mix(z, 15, e)
    assert torch.equal(h[8:10], z[:2]) and torch.equal(
        h[2:4, 2:10], z[:2, 2:10].flip(0)
    )
    assert (h[4:6] - z[:2]).equal(z[:2] - h[6:8])
    assert (h[4:6] - z[:2]).square().sum() == (h[2:4] - z[:2]).square().sum()
    for k, t in enumerate((19, 23, 27), 5):
        h = run.mix(h, t, e)
        assert torch.equal(h[k * 2 : k * 2 + 2, :e], h[:2, :e])
        assert torch.equal(h[k * 2 : k * 2 + 2, e:], h[2:4, e:])
        if k < 7:
            assert h[(k + 1) * 2 : (k + 2) * 2].equal(h[2:4])
    h[8, 0, 0] += 1
    with pytest.raises(ValueError):
        run.mix(h, 28, e)
