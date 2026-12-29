import numpy as np
import pytest

from experiments.cale import pivot_relay as p


def test_disjoint_fresh_pairs_and_positions():
    a, b = p.panels()
    assert len(a) == len(b) == 96
    assert len(set(map(frozenset, a + b + p.prior.p.sample()))) == 408
    assert [k["start"] for k in p.inputs()["meta"]] == [[45, 45], [46, 46]]
    assert len(p.TAGS) == len(p.INDEX) == 32
    for left, right, all_ in (
        ("letters", "seps", "data"),
        ("data", "tail", "all"),
        ("last", "rest", "tail"),
    ):
        assert sorted(p.REGIONS[left] + p.REGIONS[right]) == list(p.REGIONS[all_])


def test_chain_is_paired_and_never_credits_a_missing_step():
    x = {
        t: {
            k: np.ones((96, 2), dtype=int)
            for k in ("other", "native", "gap", "target_gap")
        }
        for t in p.TAGS
    }
    x["send.all"]["other"][0, 0] = 0
    x["hold.all"]["native"][1, 0] = 0
    x["post27"]["other"][1, 1] = 0
    terms = p.terms(x)
    assert p.chain(x).sum(0).tolist() == [94, 95]
    assert terms["route.joint.0.wins"][0].sum() == 94 and len(terms) == 126


def test_target_sites_and_layer_subsets_use_same_cue_direction():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_relay_gpu as run

    h = torch.arange(64 * 30 * 3).reshape(64, 30, 3)
    z = run.pack(h)
    z[p.INDEX["rescue"]] = z[1]
    for i in (20, 23, 27):
        u = run.pack(run.copy_outputs(h, 12, i))
        for track in p.TRACKS:
            pos = (
                set(p.REGIONS.get(track, range(18)))
                if i in p.STAGES.get(track, p.LAYERS)
                else set()
            )
            for d, donor in (("hold", 0), ("send", 1)):
                j = p.INDEX[d + "." + track]
                for t in range(30):
                    assert u[j, :, t].equal(z[donor if t - 12 in pos else j, :, t])
        assert u[p.INDEX["rescue"]].equal(z[1])


def test_late_branch_is_complement_of_first_cut_and_restores_other_rows():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_relay_gpu as run

    z = torch.arange(2 * 29 * 6, dtype=torch.float32).reshape(2, 29, 6).repeat(32, 1, 1)
    h = run.boundary(z, 11, 15)
    v = run.pack(h)
    for k, t in enumerate(p.TAGS):
        if t.startswith("hold."):
            assert v[k].equal(v[1])
        if t.startswith("send."):
            assert v[k].equal(v[0])
    v[
        [
            i
            for name, i in p.INDEX.items()
            if name.startswith("hold.")
            or name in ("prefix", "post19", "post23", "post27", "late", "rescue")
        ],
        :,
        11:,
    ] += 17
    run.boundary(h, 11, 19)
    assert v[5, :, :11].equal(v[0, :, :11]) and v[5, :, 11:].equal(v[1, :, 11:])
    assert v[8, :, :11].equal(v[1, :, :11]) and v[8, :, 11:].equal(v[0, :, 11:])
    run.boundary(h, 11, 23)
    run.boundary(h, 11, 27)
    assert v[7:, :, :11].equal(v[0, :, :11].expand_as(v[7:, :, :11]))
    assert v[9].equal(v[7])
    v[9, 0, 0, 0] += 1
    with pytest.raises(ValueError):
        run.boundary(h, 11, 28)
