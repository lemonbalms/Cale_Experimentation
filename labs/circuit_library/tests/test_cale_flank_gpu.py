import pytest

torch = pytest.importorskip("torch")
from experiments.cale import flank_plan as p
from experiments.cale import tandem_gpu as g


def test_nonconsecutive_resume_and_live_take_identical_checkpoints():
    def saved_resume(cuts):
        step = cuts[0]
        for cut, after in g.checkpoints(cuts):
            assert step == cut
            for k in range(cut + 1, (after or cut) + 1):
                assert step + 1 == k
                step = k
        return step

    assert saved_resume((19, 23)) == 23
    assert saved_resume((19, 20, 21, 22, 23)) == 23
    assert list(g.checkpoints((19, 23))) == [(19, 23), (23, None)]
    with pytest.raises(ValueError):
        g.checkpoints((19, 19))


def test_source_gap_matches_donors_and_preserves_true_prefix():
    z = torch.randn(8, 64, 48, generator=torch.Generator().manual_seed(507)).bfloat16()
    z[:, :-40] = 1
    for r in p.generate(next(iter(p.SEEDS)))[::16][:2]:
        sites = p.sites(r)
        h = z.clone()
        if not r["region"]:
            h[4:, sites["both"]] = h[:4, sites["both"]]
        before = h.clone()
        gap = p.source_gap(h, sites)
        out, _ = g.factorial(h, sites, p)
        assert len(g.keys(p)) == 53
        for site in p.SITES:
            a, b = [out[f"{d}.{site}.live"].double().flatten(1) for d in p.MASKS]
            diff = (a - b).abs().amax(1)
            torch.testing.assert_close(
                diff, torch.tensor(gap[site], dtype=torch.float64)[:, 0]
            )
            assert bool(diff.any()) == bool(r["region"])
            for donor in p.MASKS:
                arm = f"{donor}.{site}.live"
                got = g.send_full(h, sites, arm, out[arm])
                got[:, sites[site]] = h[:, sites[site]]
                assert torch.equal(got, h)
        assert torch.equal(before, h)
