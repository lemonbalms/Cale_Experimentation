"""Test reference binding, recovered weights and held-out screen independently."""

import numpy as np
import pytest

from experiments.cale import pivot_littoral_screen as screen

p = screen.p


def synthetic():
    # A key at 62 moves mass from 40 to 63. Only value 63 changes.
    prob = np.zeros((64, 2, len(screen.b.KEYS), 2, 64))
    for i, k in enumerate(screen.b.KEYS):
        swap = int(62 in p.SITES[k])
        prob[:, :, i, swap, 40] = 1
        prob[:, :, i, 1 - swap, 63] = 1
    value = np.zeros((64, 2, 2, 64))
    value[..., 63] = np.array([2.0, 1.0])
    scores = []
    for q, g, k, v in p.CORNERS:
        take = int(63 in p.SITES[v] and bool(62 in p.SITES[k]) != bool(q))
        scores.append(take * value[..., 63])
    f = np.stack(scores, -1)
    row = {"local": {str(h): f[:, j].transpose(1, 2, 0) for j, h in enumerate(p.HEADS)}}
    ix = [
        p.CORNERS.index((q, 0, k, v))
        for k in p.BINARY
        for v in p.BINARY
        for q in (0, 1)
    ]
    edit = np.zeros((64, 2, 2, 3, 2, 41))
    for r, site in enumerate([62, 63]):
        edit[:, :, :, r, :, site - 23] = 2 * value[..., 63, None]
        edit[:, :, :, 2, 1, site - 23] = 2 * value[..., 63]
    return row, {
        "probability": prob,
        "value": value,
        "single": edit,
        "anchor": f[..., ix],
    }


def test_generated_attention_reconstructs_all_110_combinations_and_singletons():
    row, entry = synthetic()
    x = screen.compute(row, entry)
    np.testing.assert_array_equal(x["predicted"], x["observed"])
    assert x["observed"].shape == (64, 2, 2, 110)
    jobs = [[x] * 24] * 3
    a = screen.conditions(jobs, 0)
    stats = screen.profile(a, 0, 1)
    assert stats["whole"]["observed"] == 2 and stats["all"]["relative"] == 0
    assert stats["valueSingles"]["mae"] == 0 and stats["terms"][63] == 2
    assert stats["alignment"]["lower"] == 0
    for r, winner in enumerate((62, 63)):
        t = screen.transfer([a, a, a], 0, 0, r)
        assert t["position"] == winner
        assert t["groups"][0]["aboveHalf"] == [8, 8]


def test_alignment_is_item_paired_and_has_95_alternatives():
    rng = np.random.default_rng(31)
    x = rng.normal(size=(16, 96, 64))
    y = rng.normal(size=x.shape)
    t = (x * y).sum(-1)
    d = screen.alignment(x, y, t)
    assert d["lower"] == 95 and d["matched"] < 1e-12
    assert (
        screen.alignment(x, np.roll(y, 4, axis=1), np.roll(t, 4, axis=1))["lower"] < 95
    )


def test_changed_anchor_and_mismatched_undo_are_rejected():
    row, entry = synthetic()
    entry["single"][0, 1, 0, 0, 1, -1] += 1
    with pytest.raises(ValueError, match="singleton"):
        screen.original(row, entry)
    entry["anchor"][0, 0, 0, 0] += 1
    with pytest.raises(ValueError, match="different head"):
        screen.original(row, entry)


def test_archive_binding_rejects_a_different_trace(tmp_path):
    f = tmp_path / "archive.npz"
    np.savez(
        f,
        job=0,
        trace="a",
        plan=screen.lab_plan.digest(screen.b.PLAN),
        **{k: np.array([]) for k in screen.SHAPES},
    )
    with pytest.raises(ValueError, match="binding"):
        screen.load(f, 0, "different")
    with pytest.raises(ValueError, match="measurements"):
        screen.load(f, 0, "a")
