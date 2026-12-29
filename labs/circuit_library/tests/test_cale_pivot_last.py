import numpy as np
import pytest

from experiments.cale import pivot_last as p


def test_isolated_lists_windows_and_controls():
    seen = {frozenset(w) for panel in p.PAST for w in panel}
    for key in p.GROUPS:
        study = p.Study(key)
        current = {frozenset(w) for panel in study.panels() for w in panel}
        assert len(current) == 192 and not current.intersection(seen)
        seen.update(current)
        assert len(study.I) == 32
        assert set(study.steps) == set(range(25, 28 if key == "last" else 40))
        assert len(study.metadata(0)["words"]) == 128
        assert [m["length"][0] for m in study.inputs()["meta"]] == [63, 64, 63, 64]
        assert [len(p.masks(g)) for g in range(3)] == [7] * 3
        x = {
            k: {v: np.zeros((96, 2)) for v in ("native", "other", "target_gap", "gap")}
            for k in p.ARMS
        }
        x["111"]["other"][:, 1] = 1
        terms = p.terms(key, {"A": x, "B": x})
        assert (terms["A.drop.2.1.wins"][0] == 1).all()
        assert (terms["B.solo.2.1.wins"][0] == 0).all()


def test_sender_only_moves_controlled_component():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_last_gpu as g

    z = torch.zeros(32, 2, 18, 640)
    z[0, 0] = 2
    z[29:] = z[0]
    ref = z[5].clone()
    ref.add_(1)
    g.source(z, ref)
    assert z[8, :, [-6], g.SL].eq(1).all() and not z[8, :, -3].any()
    assert z[10, :, -3, g.SL].eq(1).all() and not z[10, :, -6].any()
    assert z[9].equal(z[8] + z[10])
    assert z[29, 1, -3, g.SL].eq(2).all() and not z[29, 1, -2].any()
    assert z[9].count_nonzero() == 512
    a = np.asarray(g.controls(z))
    assert (
        a.shape == (2, 4, 3)
        and np.allclose(a[:, :, 1], 1)
        and np.allclose(a[:, :, 2], 0)
    )
    for j, k in ((11, -4), (12, -2)):
        assert z[j, :, k].equal(z[9, :, -3])
        assert not z[j, :, -3].any()


@pytest.mark.parametrize("key", ["last", "windows"])
def test_query_preserved_and_repaired_for_each_read(key):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_last_gpu as g

    study = p.Study(key)
    state = torch.zeros(32, 2, 18, 4)
    state[9, :, -3] = 1
    state[15:29, :, -3] = 1
    h = state.flatten(0, 1)
    audit = {"reads": []}
    g.boundary(h, 0, 24, key)
    for i, group in study.steps.items():
        h2 = g.hybrid(h, group)
        before, after = g.pack(h), g.pack(h2)
        assert after[:, :, -1].equal(before[:, :, -1])
        for k, bits in enumerate(p.BITS, 16):
            ref = k if bits[group] == "1" else p.I["first"]
            assert after[k, :, -3:-1].equal(before[ref, :, -3:-1])
        assert (
            after[27, :, -3].equal(before[27, :, -3]) and after[28, :, -3].eq(0).all()
        )
        assert after[27, :, -2].eq(0).all()
        # Sum over the causal prefix to mimic transmission through a reader.
        h = h + g.readout(h.cumsum(1), h2.cumsum(1), group, i, audit)
        g.boundary(h, 0, i, key)
    assert len(audit["reads"]) == len(study.steps)
    assert all(min(a[1]) > 0 for a in audit["reads"])
    z = g.pack(h)
    for a, b in study.REPLAYS:
        if a in study.FINAL_ONLY:
            assert z[p.I[a], :, -1].equal(z[p.I[b], :, -1])
            assert not z[p.I[a], :, :-1].equal(z[p.I[b], :, :-1])
        else:
            assert z[p.I[a]].equal(z[p.I[b]])
    for n in range(3):
        assert z[23, 0, -1, 0] > z[23 - (1 << (2 - n)), 0, -1, 0]
    assert not z[16, :, -1].any()
    if key == "last":
        assert not z[16:29, :, :-1].any() and z[15, :, -3].any()
    else:
        assert z[15].equal(z[19])
