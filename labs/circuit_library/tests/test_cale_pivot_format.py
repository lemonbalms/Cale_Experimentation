import numpy as np
import pytest

from experiments.cale import pivot_format as f


def test_formats_and_nonoverlap():
    past = {frozenset(w) for z in f.p.PAST + f.p.panels() for w in z}
    for key in ("fixed", "shift"):
        spec = f.Study(key)
        new = {frozenset(w) for z in spec.panels() for w in z}
        assert len(new) == 192 and not new & past
        past.update(new)
        assert len(spec.metadata(1)["words"]) == 128
        for m in spec.inputs()["meta"]:
            assert m["layout_length"] == m["length"][0] + (0 if key == "fixed" else 2)
        for c in f.LAYOUTS:
            ids = f.suffix(key, c)[1]
            if key == "fixed":
                assert tuple(ids[i] for i in (1, 4)) == tuple(198 - int(k) for k in c)
                assert ids[2:4] == (248045, 74455)
            else:
                assert ids[3:5] == (248045, 74455)
                assert sorted(ids) == sorted(f.suffix("shift", "00")[1])
                for arm, target in (("lf", 198), ("space", 15231)):
                    assert [ids[i] for i in f.sites(key, c)[arm]] == [target, target]


def test_masks_and_direction_rows():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_format_gpu as g

    for key, n in (("fixed", 7), ("shift", 9)):
        x = torch.arange(8 * n * 4).reshape(4, 1, 2, n, 4).float().repeat(1, 8, 1, 1, 1)
        baseline = x.clone()
        y = g.combine(x, x[:, 0] + 1, key)
        assert np.shape(y) == (4, 4, 2)
        for j, code in enumerate(f.LAYOUTS):
            assert (x[j, 3] == baseline[j, 3] + 1).all()
            for k, ids in enumerate(f.sites(key, code).values(), 4):
                u = x[j, k] - baseline[j, k]
                assert u[:, list(ids)].sum() == u.sum() == len(ids) * 8
        assert x[:, :3].equal(baseline[:, :3])


def test_swaps_stay_in_format_and_reset_on_schedule():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_format_gpu as g

    h = (
        torch.arange(8 * 30)
        .float()
        .reshape(4, 1, 2, 30, 1)
        .repeat(1, 8, 1, 1, 1)
        .flatten(0, 2)
    )
    before = h.clone()
    for i in range(28):
        g.boundary(h, 10, i)
        v = g.pack(h)
        assert v[:, 0].equal(g.pack(before)[:, 0])
        if 15 <= i < 27:
            assert v[:, 1, :, 2:10].equal(v[:, 0, :, 2:10].flip(1))
        if i >= 19:
            assert v[:, 2:].equal(v[:, :1].expand_as(v[:, 2:]))
    assert h.equal(before)
