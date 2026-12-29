import numpy as np
import pytest

from experiments.cale import pivot_rank as p


def test_no_calibration_items_or_output_choices_used_for_confirmation():
    study = p.Study()
    old = {frozenset(w) for panel in p.PAST for w in panel}
    fresh = {frozenset(w) for panel in study.panels() for w in panel}
    assert len(fresh) == 192 and not fresh.intersection(old)
    assert len(study.metadata(0)["words"]) == 128
    assert len(p.I) == 32 and len(p.REPLAYS) == 6
    assert all(p.I[tag] == r for r, tag in p.REF.items())


def test_weight_edits_rotate_the_input_and_restore_all_original_matrices(tmp_path):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_rank_gpu as g

    for j in range(3):
        x = np.zeros((6, 2, 8), np.float64)
        x[:, 0, 0] = 2
        x[:, 1, 2] = 4
        np.save(tmp_path / f"directions-{j}.npy", x)
    dirs, hashes = g.axes(tmp_path)
    assert len(hashes) == 3
    w = torch.ones((16, 8), dtype=torch.bfloat16)
    bank, rec = g.variants(w, w.clone(), 8, dirs[0])
    for axis, col in zip(p.AXES, (0, 2), strict=True):
        assert bank[axis, "restore"].equal(w)
        assert rec[axis]["remove"]["relative_error"] == 0
        assert rec[axis]["plus"]["cos"] == rec[axis]["minus"]["cos"] == 0
        assert not bank[axis, "remove"][8:, col].any()
        for name, offset in (("plus", 1), ("minus", -1)):
            assert (bank[axis, name][8:, col + 1] == 1 + offset).all()
            assert bank[axis, name][:8].equal(w[:8])
            assert rec[axis]["remove"]["size"] == rec[axis][name]["size"]
    h = torch.ones(64, 9, 8, dtype=w.dtype)
    y = torch.nn.functional.linear(h, w)
    out, damage = g.project(h, y, bank, 8)
    assert damage.shape == (8, 3, 2)
    for pair, idx in g.ROWS.items():
        assert g.pack(out)[idx].equal(
            g.pack(torch.nn.functional.linear(h, bank[pair]))[idx]
        )
    with pytest.raises(ValueError, match="checkpoint"):
        g.variants(w, w + 1, 8, dirs[0])


def test_distinct_trajectories_are_branched_only_after_layer_31():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_rank_gpu as g

    z = torch.zeros(32, 2, 18, 4)
    z[8] = 1
    z[9] = 2
    z[0] = z[4] = 3
    h = z.flatten(0, 1)
    g.boundary(h, 0, 31)
    for rows in g.ROWS.values():
        assert z[rows].equal(z[[0, 8, 9]])
    z[g.I["original.restore.clean"], 0, 0] = 5
    with pytest.raises(ValueError, match="restore"):
        g.boundary(h, 0, 32)
